"""模組 ③ 再生技術可行性評估：graph 的一站（多 agent 辯論）。

流程（每個代碼各做一次，逐代碼存放結果）：
1. waste_inputs()：從工單的必要資訊 required_info 整理每個「廢棄物代碼 × 製程別代碼」的輸入（含同代碼的再利用案例）
2. assess()：每個代碼跑一次辯論（debate.py），把提案加上來源（由程式補，不讓 LLM 產生來源），
   並記下成本（RunStats：呼叫次數、token、秒數、實際回答的模型）
3. 有 ⑥（grounding）時：檢查與修正後仍「沒有來源支持」的主線項目退回辯論一次（debate.finish_debate）

缺的資料由 agent 上網查（政府、期刊、學術平台、臺灣法人／基金會來源），來源依搜尋紀錄補上；
沒有可用網址的項目標 llm_inference（LLM 推論），⑥ 會標示出來。
某個代碼失敗時，那個代碼的技術清單留空、錯誤記進工單 errors，其他代碼照常進行。
"""
import logging
from dataclasses import asdict

from core import process_codes, progress, waste_codes
from core.contracts import CodeTechResult, TechFeasibilityResult
from modules.m3_tech_feasibility import debate
from modules.m3_tech_feasibility.cases import cases_for
from modules.m3_tech_feasibility.schemas import CodeTrace, RunStats, WasteInput
from tools.web_search import SearchFn, tavily_search
from modules.m6_grounding.check import GroundingOptions
from modules.m6_grounding.fulltext import PgCache
from orchestrator.state import PipelineState


def waste_inputs(state: PipelineState) -> list[WasteInput]:
    """工單中要評估的每個「代碼 × 製程」的輸入，全部取自 required_info（前端選的代碼＋① 訪談的內容）。
    製程別名稱優先用工單裡的名稱，沒有時用代碼表的名稱。"""
    inputs = []
    for w in state["required_info"].wastes:
        if not w.waste_code:
            continue
        inputs.append(WasteInput(
            waste_code=w.waste_code,
            waste_name=waste_codes.name_for(w.waste_code),
            description=w.description,
            process_code=w.process_code,
            process_name=w.process_name or (process_codes.name_for(w.process_code) if w.process_code else None),
            composition=w.composition,
            properties=w.properties,
            quantity_text=w.quantity_note,
            current_handling=w.current_handling,
            cases=cases_for(w.waste_code),
        ))
    return inputs


async def assess(
    inputs: list[WasteInput], *, search: SearchFn = tavily_search, grounding: GroundingOptions | None = None,
) -> tuple[TechFeasibilityResult, RunStats, list[str], list[CodeTrace]]:
    """每個代碼跑一次辯論。回傳（成果, 成本紀錄, 錯誤訊息, 每個代碼的紀錄）；紀錄與 results 順序相同。
    grounding：模組 ⑥ 的來源檢查（graph 會給；None 時不檢查，單元測試用）。"""
    stats, errors, results, traces = RunStats(), [], [], []
    for w in inputs:
        trace = CodeTrace()
        try:
            candidates = await debate.run_debate(w, stats, trace, search, grounding)
        except Exception as exc:
            logging.exception("m3 agent failed (code=%s, process=%s)", w.waste_code, w.process_code)
            errors.append(f"模組 3：{w.waste_code}（{w.process_code or '無製程'}）的技術評估失敗（{type(exc).__name__}）")
            candidates = []
        stats.searches += trace.log.count()
        results.append(CodeTechResult(waste_code=w.waste_code, process_code=w.process_code,
                                      description=w.description, candidates=candidates))
        traces.append(trace)
    return TechFeasibilityResult(results=results), stats, errors, traces


async def node(state: PipelineState) -> dict:
    with progress.bind("m3"):
        result, stats, errors, traces = await assess(waste_inputs(state), grounding=GroundingOptions(cache=PgCache()))
    logging.info("m3 debate: %d requests, %d tokens, %d searches, %.1fs, models=%s",
                 stats.requests, stats.total_tokens, stats.searches,
                 stats.seconds, stats.models)
    codes = [{"waste_code": r.waste_code, "process_code": r.process_code, **asdict(t)}
             for r, t in zip(result.results, traces)]
    update: dict = {"tech_feasibility": result,
                    "trace": {**(state.get("trace") or {}), "m3": {"stats": asdict(stats), "codes": codes}}}
    if errors:
        update["errors"] = [*(state.get("errors") or []), *errors]
    return update
