"""公車路線：所有站點（道路固定，route 只決定這一班停哪些站）。

    START → route → ① → ③ → ④ →（需要釐清時：m4_ask 逐題問業者 → m4_recheck 重新判斷，最多 2 輪）→ ⑥ → END

- route：route agent 判斷情境（route_agent.py），route_rules.py 產生停靠表（模組清單），寫進工單
- 每一站結束後往下一個「有列在清單上」的站走；沒列到的站直接跳過
- ① 的多輪訪談用 interrupt 暫停詢問使用者；還沒問完就回到 ① 自己。含 ① 的流程要用
  非同步方式執行（ainvoke／astream），以 Command(resume=回答) 繼續
- ④ 第一次判斷有待確認的問題時，m4_ask 一次 interrupt 問一題（每輪最多 M4_MAX_QUESTIONS 題），
  問完由 m4_recheck 帶著回答重新判斷；還有沒問過的問題就再問一輪（最多 M4_CLARIFY_ROUNDS 輪）；沒有問題就直接到 ⑥
"""
import inspect

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

import core.contracts
from modules.m1_requirement import node as m1
from modules.m3_tech_feasibility import node as m3
from modules.m4_regulation import node as m4
from modules.m6_grounding import node as m6
from orchestrator.route_agent import decide_scenario
from orchestrator.route_rules import ROAD, plan_modules
from orchestrator.state import PipelineState

# 工單存檔時允許還原的自訂格式（core/contracts.py 的所有 pydantic 格式）；
# 沒登記的格式在 LangGraph 未來版本會被擋下、無法從存檔讀回
CHECKPOINT_ALLOWED_TYPES = [
    (cls.__module__, cls.__name__)
    for _, cls in inspect.getmembers(core.contracts, inspect.isclass)
    if issubclass(cls, BaseModel) and cls.__module__ == core.contracts.__name__
]


def make_serializer() -> JsonPlusSerializer:
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWED_TYPES)


async def route(state: PipelineState) -> dict:
    d = await decide_scenario(state["question"])
    # 第一句話也交給 ① 擷取（三種情境都經過 ①），放在只跑一次的 route 站
    return {"scenario": d.scenario, "route_reason": d.reason, "module_plan": plan_modules(d.scenario), "status": "running",
            "m1": await m1.start_m1(state, d.scenario)}


def _next_planned(state: PipelineState, after: str) -> str:
    """固定站序中，after 之後第一個列在停靠表上的站。"""
    for module in ROAD[ROAD.index(after) + 1:]:
        if module in state["module_plan"]:
            return module
    return "m6"  # 保險：⑥ 必經


def after_m1(state: PipelineState) -> str:
    # ① 每執行一次只處理一輪（提問 → 暫停 → 回答）；還沒問完就再回到 ①
    return "m1" if not m1.is_done(state) else _next_planned(state, "m1")


def after_m4(state: PipelineState) -> str:
    return "m4_ask" if m4.needs_answer(state) else "m6"


def after_m4_ask(state: PipelineState) -> str:
    return "m4_ask" if m4.needs_answer(state) else "m4_recheck"


def after_m4_recheck(state: PipelineState) -> str:
    # 重新判斷後還有沒問過的問題（且沒到輪數上限）就再問一輪
    return "m4_ask" if m4.needs_answer(state) else "m6"


def postgres_checkpointer():
    """正式環境的工單存檔：存在 PostgreSQL 的 langgraph schema（共用 core/pg_client.py 的連線池，
    呼叫前需先 await pg_client.open_pool()；資料表由 db_setup/init_db.py 建立）。"""
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    from core import pg_client
    return AsyncPostgresSaver(pg_client.get_pool(), serde=make_serializer())


def build_graph(checkpointer=None):
    """組出整條路線。checkpointer 預設用記憶體存檔（測試用）；正式環境傳 postgres_checkpointer()。"""
    builder = StateGraph(PipelineState)
    builder.add_node("route", route)
    for name, module in (("m1", m1), ("m3", m3), ("m4", m4), ("m6", m6)):
        builder.add_node(name, module.node)
    builder.add_node("m4_ask", m4.ask_node)
    builder.add_node("m4_recheck", m4.recheck_node)

    builder.add_edge(START, "route")
    builder.add_edge("route", "m1")
    builder.add_conditional_edges("m1", after_m1, ["m1", "m3", "m4"])
    builder.add_edge("m3", "m4")
    builder.add_conditional_edges("m4", after_m4, ["m4_ask", "m6"])
    builder.add_conditional_edges("m4_ask", after_m4_ask, ["m4_ask", "m4_recheck"])
    builder.add_conditional_edges("m4_recheck", after_m4_recheck, ["m4_ask", "m6"])
    builder.add_edge("m6", END)

    if checkpointer is None:
        checkpointer = InMemorySaver(serde=make_serializer())
    return builder.compile(checkpointer=checkpointer)
