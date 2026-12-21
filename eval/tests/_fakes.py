"""單元測試共用：假的 LLM 回答，以及自動代答 interrupt、把流程跑到底的工具。
不呼叫真的 LLM（pydantic-ai FunctionModel 取代各 agent 的模型），免費且結果固定。
"""
import json
import re
import sys
from contextlib import ExitStack
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from langgraph.types import Command  # noqa: E402
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart  # noqa: E402
from pydantic_ai.models.function import AgentInfo, FunctionModel  # noqa: E402

from modules.m3_tech_feasibility.agents import consultant_agent, manager_agent, tech_agent, waste_agent  # noqa: E402
from modules.m4_regulation.agents import regulation_agent  # noqa: E402
from modules.m6_grounding.judge import judge_agent  # noqa: E402
from modules.m6_grounding.repair import repair_agent  # noqa: E402
from modules.m1_requirement.agents import extraction_agent, reply_agent  # noqa: E402
from orchestrator.route_agent import route_agent  # noqa: E402
from orchestrator.state import new_pipeline_state  # noqa: E402

PROCESS = "220001"   # 製程別代碼（射出成型程序）
INDUSTRY = "99"      # 行業別代碼（不明廢棄物棄置場；代碼表上一定有）


def new_state(run_id: str = "run-1", codes: list[str] | None = None, question: str = "測試問題", **kw) -> dict:
    """測試用工單：前端選了 codes（預設 D-0299）、行業別 INDUSTRY、製程別 PROCESS。"""
    return new_pipeline_state(run_id, "u1", question, codes or ["D-0299"], INDUSTRY, PROCESS, **kw)


class MemoryCache:
    """⑥ 全文快取的記憶體版（取代 PostgreSQL 的 PgCache），只在這次測試內有效。"""

    def __init__(self):
        self._data: dict[str, str | None] = {}

    async def get(self, url: str) -> tuple[bool, str | None]:
        return (url in self._data, self._data.get(url))

    async def put(self, url: str, content: str | None) -> None:
        self._data[url] = content


def _tool(info: AgentInfo, args: dict) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


def _out(info: AgentInfo, obj) -> ModelResponse:
    """③ 角色的假回答：工具輸出模式（非 Claude 的角色）呼叫輸出工具，PromptedOutput 模式（Claude）輸出 JSON 文字。"""
    if info.output_tools:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, obj)])
    return _json(obj)


def _ev(urls, quote: str = "這是政府文件的摘要內容") -> list[dict]:
    """一句一證的證據：每個網址一筆（說法、網址、引句）；引句預設是假搜尋的摘要「這是政府文件的摘要內容」。"""
    return [{"claim": "理由", "url": u, "quote": quote} for u in urls]


def _json(obj) -> ModelResponse:
    """PromptedOutput 的假回答：輸出 JSON 文字（③ 的 agent 改用 PromptedOutput，Claude 不接受強制工具呼叫）。"""
    return ModelResponse(parts=[TextPart(json.dumps(obj, ensure_ascii=False))])


def _prompt_text(messages) -> str:
    return messages[-1].parts[-1].content


def make_fake_extract(skip_first: int = 0):
    """extraction_agent：回答提示詞 [剛問的子項] 那一格（內容「子項 內容」）；問了題目的前 skip_first 輪什麼都沒回報，
    沒有 [剛問的子項]（第一句話的擷取、確認階段）時也不回報，也不算一輪。"""
    turn = {"n": 0}

    def _fn(messages, info: AgentInfo) -> ModelResponse:
        m = re.search(r"\[剛問的子項\]\n(\w+)（waste_code: ([^）]+)）", _prompt_text(messages))
        if m is None:
            return _tool(info, {"answers": []})
        turn["n"] += 1
        if turn["n"] <= skip_first:
            return _tool(info, {"answers": []})
        code = None if m.group(2) == "無" else m.group(2)
        return _tool(info, {"answers": [{"sub_item_id": m.group(1), "status": "answered",
                                         "value": f"{m.group(1)} 內容", "waste_code": code}]})
    return _fn


def fake_reply(messages, info: AgentInfo) -> ModelResponse:
    """reply_agent：「回覆：」加上下一題。"""
    return ModelResponse(parts=[TextPart("回覆：" + _prompt_text(messages).split("[下一題]\n")[-1])])


def make_fake_route(scenario: int):
    def _fn(messages, info: AgentInfo) -> ModelResponse:
        return _tool(info, {"scenario": scenario, "reason": f"測試：情境 {scenario}"})
    return _fn


FAKE_TECH = {"tech_name": "測試技術", "application": "測試用途", "replaced_material": "測試原料", "reason": "測試理由"}


def _first_prompt(messages) -> str:
    return next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt")


def fake_m3_waste(messages, info: AgentInfo) -> ModelResponse:
    """③ 辯論的 waste：第一輪整理事實，質疑輪不提意見。"""
    if "輪質疑" in _first_prompt(messages):
        return _out(info, {"critiques": []})
    return _out(info, {"facts": [{"item": "成分", "content": "測試成分", "inferred": True}], "missing": []})


def fake_m3_proposer(messages, info: AgentInfo) -> ModelResponse:
    """③ 辯論的 tech、consultant：每次都提出一項 FAKE_TECH，質疑輪不提意見。"""
    if "輪質疑" in _first_prompt(messages):
        return _out(info, {"critiques": [], "proposals": [FAKE_TECH]})
    return _out(info, {"proposals": [FAKE_TECH]})


def fake_m3_manager(messages, info: AgentInfo) -> ModelResponse:
    """③ 辯論的 manager：挑 tech 的第一項。"""
    return _json({"selected": ["T1"], "reason": "測試"})


def _items_in(messages) -> list[int]:
    prompt = next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt")
    return [int(n) for n in re.findall(r"第 (\d+) 項｜", prompt)]


def _evidence_counts_in(messages) -> dict[int, int]:
    """判斷者提示詞中每一項有幾條證據（「證據 k：」的行數）。"""
    prompt = next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt")
    parts = re.split(r"第 (\d+) 項｜", prompt)
    return {int(parts[k]): len(re.findall(r"證據 \d+：", parts[k + 1])) for k in range(1, len(parts), 2)}


def fake_m6_judge(messages, info: AgentInfo) -> ModelResponse:
    """模組 6 判斷者：用途與每條證據都判「支持」。"""
    return _out(info, {"items": [{"item": i, "application": "支持", "explanation": "測試", "uncovered_sentences": [],
                                  "evidence_verdicts": [{"evidence_no": k, "verdict": "支持"} for k in range(1, n + 1)]}
                                 for i, n in _evidence_counts_in(messages).items()]})


def fake_m6_repair(messages, info: AgentInfo) -> ModelResponse:
    """模組 6 修正 agent：每一項都放棄（找不到來源）。"""
    return _out(info, {"items": [{"item": i, "reason": "r", "gave_up": True} for i in _items_in(messages)]})


def fake_m4(messages, info: AgentInfo) -> ModelResponse:
    """模組 4 法規 agent：不查閱、不引用（⑥ 會判沒有來源支持並退回 1 次）。"""
    return _tool(info, {"verdict": "依據不足", "reasons": ["測試"], "questions": [], "authority": "未查到",
                        "applicable_item": "未查到", "procedure": "未查到", "effective": "未查到", "cited_refs": []})


def fake_models(scenario: int = 1, skip_first: int = 0) -> ExitStack:
    """with fake_models(): 期間 route agent 回答 scenario，模組 1、3、4、6 的 agent 都改用假回答。"""
    stack = ExitStack()
    stack.enter_context(route_agent.override(model=FunctionModel(make_fake_route(scenario))))
    stack.enter_context(waste_agent.override(model=FunctionModel(fake_m3_waste)))
    stack.enter_context(tech_agent.override(model=FunctionModel(fake_m3_proposer)))
    stack.enter_context(consultant_agent.override(model=FunctionModel(fake_m3_proposer)))
    stack.enter_context(manager_agent.override(model=FunctionModel(fake_m3_manager)))
    stack.enter_context(regulation_agent.override(model=FunctionModel(fake_m4)))
    stack.enter_context(judge_agent.override(model=FunctionModel(fake_m6_judge)))
    stack.enter_context(repair_agent.override(model=FunctionModel(fake_m6_repair)))
    stack.enter_context(extraction_agent.override(model=FunctionModel(make_fake_extract(skip_first))))
    stack.enter_context(reply_agent.override(model=FunctionModel(fake_reply)))
    return stack


def auto_answer(prompt: dict) -> dict:
    """依暫停時的提問自動代答：確認階段回「確認」，其他回「測試回答」。"""
    return {"text": "確認" if prompt["stage"] == "confirming" else "測試回答"}


async def drive(graph, state: dict, answer_fn, *, max_rounds: int = 30):
    """把流程跑到底：遇到 interrupt 就用 answer_fn(提問) 代答。
    回傳（依序經過的站, 最終工單, 收到的提問清單）。"""
    config = {"configurable": {"thread_id": state["run_id"]}}
    path, prompts = [], []
    payload = state
    for _ in range(max_rounds):
        interrupted = None
        async for update in graph.astream(payload, config, stream_mode="updates"):
            for key, value in update.items():
                if key == "__interrupt__":
                    interrupted = value[0].value
                else:
                    path.append(key)
        if interrupted is None:
            break
        prompts.append(interrupted)
        payload = Command(resume=answer_fn(interrupted))
    final = (await graph.aget_state(config)).values
    return path, final, prompts
