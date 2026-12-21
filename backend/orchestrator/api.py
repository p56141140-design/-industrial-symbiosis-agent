"""唯一與前端對接的窗口（服務櫃台）：收件 → 開工單或讀回工單 → 交給 graph.py → 回傳結果或待回答的問題。

刻意保持很薄，流程邏輯都在 graph.py。
graph 由 main.py 啟動時放在 app.state.graph。

窗口：
- POST /api/pipeline/run              送出第一句話與前端選的代碼、行業別、製程別，開始一次流程（SSE）；
                                      情境由 route agent 依第一句話判斷
- POST /api/pipeline/runs/{id}/input  回覆暫停中的流程（SSE）：JSON {"text": 使用者的訊息}
- GET  /api/pipeline/runs/{id}        查詢執行狀態與各模組成果
- GET  /api/pipeline/runs/{id}/report      總結報告（markdown；流程完成後才有，否則 409）
- GET  /api/pipeline/runs/{id}/report.pdf  總結報告 PDF（下載）
- GET  /api/reference/waste_codes     參考資料（廢棄物代碼清單），不屬於任何模組
- GET  /api/reference/process_codes   參考資料（製程別代碼清單，6 位數），不屬於任何模組
- GET  /api/reference/industry_codes  參考資料（行業別代碼清單），不屬於任何模組

SSE 事件（兩個 POST 窗口相同）：
- status    {"station", "kind", "text"}：某一站開始（kind=start，「目前進行……」）或進行到某個階段（kind=step）；
            由各站的 core/progress.py 送出
- progress  {"station", "label", "step", "total", "result"}：某一站剛跑完；step／total＝停靠表中的第幾站／共幾站（route 為 0）；
            result＝這一站的成果（前端先顯示成果再顯示「完成」；route 為 null）
- final     {"run_id", "status", "prompt", "result", "error"}：status 為
            waiting_user（prompt 是要問使用者的內容）、completed 或 failed
- done      {}

流程完成（status=completed）時，把工單的基本資料與各站成果寫進
outputs/runs/pipeline/<時間>-<run_id>/result.json；工單存檔 30 天後刪除，成果以這份為準。
"""
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from core import industry_codes, process_codes, user_keys, waste_codes
from core.config import settings
from core.contracts import UserRole
from orchestrator import report
from orchestrator.state import new_pipeline_state

router = APIRouter(prefix="/api")

STATION_LABELS = {
    "route": "判斷情境",
    "m1": "需求訪談",
    "m3": "技術確定",
    "m4": "法規風險確認",
    "m6": "來源確認",
}

# 各站的成果在工單裡的鍵：update 含這個鍵才算這一站完成（① 另外看訪談是否結束）
# ④ 重新判斷那一站的成果算 ④ 完成（m4_ask 只是提問，不送 progress）
_STATION_ALIAS = {"m4_recheck": "m4"}
_STATION_RESULT = {"m1": "required_info", "m3": "tech_feasibility", "m4": "regulation", "m6": "grounding"}

# 交給前端的模組成果（沒停靠的站不會出現）
_RESULT_KEYS = (
    "scenario", "route_reason", "module_plan", "required_info",
    "tech_feasibility", "regulation", "grounding", "errors",
)

# 工單的基本資料（寫進 result.json）
_BASIC_KEYS = ("run_id", "user_id", "question", "selected_codes", "industry_code", "process_code", "user_role", "status")

# 正式流程完成時的 result.json 存放處（單元測試會換成暫存資料夾）
RESULTS_DIR = Path(__file__).resolve().parents[2] / "outputs" / "runs" / "pipeline"

# 正在執行中的工單：同一張工單同時只跑一次，執行中又收到回覆就回 409
_running: set[str] = set()


class RunRequest(BaseModel):
    user_id: str = Field(min_length=1)
    question: str = Field(min_length=1, description="使用者的第一句話：route agent 依此判斷情境")
    selected_codes: list[str] = Field(min_length=1, max_length=1)   # 目前一次只處理一個廢棄物代碼
    industry_code: str = Field(min_length=1)
    process_code: str = Field(pattern=r"^\d{6}$")
    user_role: UserRole = Field(default="factory", description="使用者角色：factory＝工廠（產源）；reuse_org＝再利用機構")


class InputRequest(BaseModel):
    text: str = Field(min_length=1)


# ---------------------------------------------------------------------------
# 工單內容 → 回傳格式
# ---------------------------------------------------------------------------

def _jsonable(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


def _result(values: dict) -> dict:
    return {k: _jsonable(values[k]) for k in _RESULT_KEYS if k in values}


def _pending_prompt(snapshot) -> dict | None:
    """工單暫停中時，要問使用者的內容（① 站 interrupt 交出的 prompt）；沒暫停回傳 None。"""
    for interrupt in snapshot.interrupts or ():
        return interrupt.value
    return None


def _status(snapshot) -> str:
    if _pending_prompt(snapshot) is not None:
        return "waiting_user"
    return snapshot.values.get("status") or "running"


def _summary(run_id: str, snapshot, error: str | None = None) -> dict:
    return {
        "run_id": run_id,
        "status": "failed" if error else _status(snapshot),
        "prompt": _pending_prompt(snapshot),
        "result": _result(snapshot.values),
        "error": error,
    }


def _write_result(run_id: str, values: dict) -> Path:
    """流程完成時寫出 result.json（基本資料＋各站成果）與 trace.json（LLM 的過程紀錄）。回傳 result.json 的路徑。"""
    now = datetime.now()
    result = {k: values.get(k) for k in _BASIC_KEYS}
    result["finished_at"] = now.isoformat(timespec="seconds")
    result.update(_result(values))
    # ④ 向業者釐清的問與答、第一次判斷（只存檔，不送前端；可比較釐清前後）
    if values.get("m4_clarify"):
        result["m4_clarify"] = _jsonable(values["m4_clarify"])
    run_dir = RESULTS_DIR / f"{now:%Y%m%d-%H%M%S}-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "result.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    # LLM 的過程紀錄另存一份，成果檔維持精簡
    if values.get("trace"):
        (run_dir / "trace.json").write_text(json.dumps(values["trace"], ensure_ascii=False, indent=2, default=str),
                                            encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 執行 graph，邊跑邊以 SSE 回報
# ---------------------------------------------------------------------------

def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}


def _user_keys(request: Request) -> user_keys.UserKeys:
    """使用者自帶金鑰：前端每次呼叫都放在標頭（X-OpenRouter-Key、X-Tavily-Key），只用在這次請求，不存檔。
    雲端主機（settings.REQUIRE_USER_KEYS）兩把都要帶：情境 3 用不到 Tavily，但開工單時還不知道情境，
    先要求齊全，免得跑到一半才失敗。"""
    keys = user_keys.UserKeys(openrouter=request.headers.get("X-OpenRouter-Key") or None,
                              tavily=request.headers.get("X-Tavily-Key") or None)
    if settings.REQUIRE_USER_KEYS:
        if not keys.openrouter:
            raise HTTPException(status_code=401, detail="請先用 OpenRouter 登入")
        if not keys.tavily:
            raise HTTPException(status_code=401, detail="請輸入 Tavily 金鑰")
    return keys


async def _execute(request: Request, run_id: str, payload, keys: user_keys.UserKeys):
    # 整段串流（含 LangGraph 為各站開的子任務）都用這次請求帶來的金鑰
    with user_keys.use(keys):
        async for event in _execute_with_keys(request, run_id, payload):
            yield event


async def _execute_with_keys(request: Request, run_id: str, payload):
    graph = request.app.state.graph
    config = _config(run_id)
    error = None
    # 停靠表：開單時由 route 站產生；回覆暫停中的工單時從存檔讀回
    plan = (await graph.aget_state(config)).values.get("module_plan") or []
    try:
        async for mode, chunk in graph.astream(payload, config, stream_mode=["updates", "custom"]):
            if mode == "custom":
                yield _sse("status", chunk)
                continue
            for station, update in chunk.items():
                station = _STATION_ALIAS.get(station, station)
                if station == "route":
                    plan = update["module_plan"]
                # ① 每回答一輪就回傳一次；訪談結束（確認）才算完成這一站
                if station == "m1" and update["m1"]["stage"] != "ended":
                    continue
                key = _STATION_RESULT.get(station)
                if station not in STATION_LABELS or (key and key not in update):
                    continue
                step = plan.index(station) + 1 if station in plan else 0
                yield _sse("progress", {"station": station, "label": STATION_LABELS[station], "step": step,
                                        "total": len(plan), "result": _jsonable(update[key]) if key else None})
    except Exception as exc:
        logging.exception("pipeline run failed (run=%s)", run_id)
        error = f"{type(exc).__name__}: {exc}"
    finally:
        _running.discard(run_id)
    snapshot = await graph.aget_state(config)
    summary = _summary(run_id, snapshot, error)
    if summary["status"] == "completed":
        try:
            await run_in_threadpool(_write_result, run_id, snapshot.values)
        except Exception:
            # 寫檔失敗只記錄，不影響回覆使用者（成果仍在工單裡）
            logging.exception("failed to write result.json (run=%s)", run_id)
    yield _sse("final", summary)
    yield "event: done\ndata: {}\n\n"


def _stream(request: Request, run_id: str, payload, keys: user_keys.UserKeys) -> StreamingResponse:
    # 檢查與登記之間沒有 await，同一張工單不會有兩個請求同時通過
    if run_id in _running:
        raise HTTPException(status_code=409, detail="這張工單正在處理中，請等目前的回覆完成")
    _running.add(run_id)
    return StreamingResponse(_execute(request, run_id, payload, keys), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# 窗口
# ---------------------------------------------------------------------------

@router.post("/pipeline/run")
async def start_run(body: RunRequest, request: Request) -> StreamingResponse:
    keys = _user_keys(request)
    unknown = [c for c in body.selected_codes if waste_codes.name_for(c) is None]
    if unknown:
        raise HTTPException(status_code=422, detail=f"不在廢棄物代碼表的代碼：{unknown}")
    if industry_codes.name_for(body.industry_code) is None:
        raise HTTPException(status_code=422, detail=f"不在行業別代碼表的代碼：{body.industry_code}")
    if process_codes.name_for(body.process_code) is None:
        raise HTTPException(status_code=422, detail=f"不在製程別代碼表的代碼：{body.process_code}")
    run_id = str(uuid.uuid4())
    state = new_pipeline_state(run_id, body.user_id, body.question, list(dict.fromkeys(body.selected_codes)),
                               body.industry_code, body.process_code, body.user_role)
    return _stream(request, run_id, state, keys)


async def _snapshot(request: Request, run_id: str):
    """讀回工單；不存在時回 404。"""
    snapshot = await request.app.state.graph.aget_state({"configurable": {"thread_id": run_id}})
    if not snapshot.values:
        raise HTTPException(status_code=404, detail=f"找不到工單：{run_id}")
    return snapshot


@router.post("/pipeline/runs/{run_id}/input")
async def submit_input(run_id: str, request: Request) -> StreamingResponse:
    keys = _user_keys(request)
    if run_id in _running:
        raise HTTPException(status_code=409, detail="這張工單正在處理中，請等目前的回覆完成")
    snapshot = await _snapshot(request, run_id)
    prompt = _pending_prompt(snapshot)
    if prompt is None:
        raise HTTPException(status_code=409, detail=f"這張工單沒有在等待回覆（目前狀態：{_status(snapshot)}）")

    try:
        body = InputRequest.model_validate(await request.json())
    except (ValueError, ValidationError) as e:
        raise HTTPException(status_code=422, detail=f"回覆格式有誤：{e}")
    return _stream(request, run_id, Command(resume={"text": body.text}), keys)


@router.get("/pipeline/runs/{run_id}")
async def get_run(run_id: str, request: Request) -> dict:
    summary = _summary(run_id, await _snapshot(request, run_id))
    if run_id in _running:
        summary["status"] = "running"
    return summary


async def _report_sections(request: Request, run_id: str) -> list:
    snapshot = await _snapshot(request, run_id)
    if run_id in _running or _status(snapshot) != "completed":
        raise HTTPException(status_code=409, detail="流程完成後才能產生總結報告")
    # 工單最後一次存檔的時間＝流程完成的時間（報告日期用它，不用下載當天）
    return report.build_report(snapshot.values, finished=snapshot.created_at)


@router.get("/pipeline/runs/{run_id}/report")
async def get_report(run_id: str, request: Request) -> dict:
    """總結報告（markdown）：訪談整理、法規釐清問答、可行的再利用技術、法規風險；只列 ⑥ 通過的項目。"""
    return {"markdown": report.to_markdown(await _report_sections(request, run_id))}


@router.get("/pipeline/runs/{run_id}/report.pdf")
async def get_report_pdf(run_id: str, request: Request) -> Response:
    sections = await _report_sections(request, run_id)
    try:
        pdf = await run_in_threadpool(report.to_pdf, sections)
    except Exception:
        # 最常見是找不到中文字型（REPORT_FONT_PATH）
        logging.exception("failed to build report pdf (run=%s)", run_id)
        raise HTTPException(status_code=503, detail="無法產生 PDF，請確認 REPORT_FONT_PATH 的中文字型")
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="report-{run_id[:8]}.pdf"'})


@router.get("/reference/waste_codes")
async def list_waste_codes() -> list[dict]:
    """廢棄物代碼主檔（後端單一來源讀取 Excel，見 core/waste_codes.py）；純參考資料。"""
    return waste_codes.WASTE_CODES


@router.get("/reference/process_codes")
async def list_process_codes() -> list[dict]:
    """製程別代碼主檔（{code, name}，code 為 6 位數；見 core/process_codes.py）；純參考資料。"""
    return process_codes.PROCESS_CODES


@router.get("/reference/industry_codes")
async def list_industry_codes() -> list[dict]:
    """行業別代碼主檔（{code, name}；見 core/industry_codes.py）；純參考資料。"""
    return industry_codes.INDUSTRY_CODES
