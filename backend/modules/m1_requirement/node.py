"""模組 1 需求訪談：graph 的一站（三種情境都會停，問哪些子項依情境，見 field_schema.SCENARIO_SUB_ITEMS）。

每執行一次只處理「一輪」：交出要顯示的回覆 → interrupt 暫停 → 收到回答 → 處理 → 存回工單；
還沒結束就由 graph.py 再回到這一站。LangGraph 恢復時會從這一站開頭重跑到 interrupt，
所以 interrupt 之前只做不呼叫 LLM、結果固定的計算，LLM 只在收到回答之後呼叫。

訪談結束（使用者在對話中輸入「確認」）時，把答案寫進必要資訊 required_info 交給 ③，
情境 3 另交出每個代碼的再利用計畫 reuse_plans 交給 ④。
"""
import copy

from langgraph.types import interrupt

from core import industry_codes
from core.contracts import RequiredInfo, ReusePlan, Source
from modules.m1_requirement import interview
from orchestrator.state import PipelineState

INTRO = "您好，接下來會問幾個問題，了解廢棄物的狀況。不清楚的地方直接說「不知道」就可以。"


def new_m1(state: PipelineState) -> dict:
    m1 = {"stage": interview.COLLECTING, "scenario": state["scenario"], "codes": list(state["selected_codes"]),
          "answers": {}, "asks": {}, "reply": ""}
    m1["reply"] = f"{INTRO}\n\n{interview.question(interview.next_slot(m1))}"
    return m1


async def start_m1(state: PipelineState, scenario: int) -> dict:
    """開始訪談：先擷取第一句話已回答的子項，再準備第一個要問的問題。
    由 route 站呼叫（只跑一次）；① 這一站恢復時會從頭重跑到 interrupt，interrupt 之前不能呼叫 LLM。"""
    m1 = new_m1({**state, "scenario": scenario})
    await interview.prefill(m1, state["question"])
    if m1["stage"] == interview.COLLECTING:
        m1["reply"] = f"{INTRO}\n\n{interview.question(interview.next_slot(m1))}"
    return m1


def is_done(state: PipelineState) -> bool:
    return (state.get("m1") or {}).get("stage") == interview.ENDED


def _src(label: str) -> list[Source]:
    return [Source(source_type="user_provided", reference=f"模組1訪談：{label}")]


def _required_info(state: PipelineState, m1: dict) -> RequiredInfo:
    """把訪談答案補進開單時建立的必要資訊（代碼、製程別）；沒答到（不知道）的欄位留空。"""
    industry = industry_codes.name_for(state["industry_code"])
    wastes = []
    for w in state["required_info"].wastes:
        v = lambda sub_id: interview.value(m1, sub_id, w.waste_code)  # noqa: E731
        hazard = v("hazard")
        fields = {"composition": v("composition"), "quantity_note": v("stability"),
                  "properties": f"是否有害：{hazard}" if hazard else None,
                  "current_handling": v("current_handling"),
                  "description": f"行業別：{industry}" if industry else None}
        fields = {k: x for k, x in fields.items() if x}
        sources = {**w.sources, **{k: _src(k) for k in fields}}
        wastes.append(w.model_copy(update={**fields, "sources": sources}))
    return RequiredInfo(wastes=wastes)


def _reuse_plans(m1: dict) -> dict[str, ReusePlan]:
    return {c: ReusePlan(planned_tech=interview.value(m1, "planned_tech", c) or "未提供",
                         product_use=interview.value(m1, "product_use", c) or "未提供")
            for c in m1["codes"]}


async def node(state: PipelineState) -> dict:
    m1 = copy.deepcopy(state.get("m1")) or new_m1(state)
    answer = interrupt({"phase": "interview", "stage": m1["stage"], "reply": m1["reply"]})
    text = answer.get("text", "") if isinstance(answer, dict) else str(answer)
    await interview.process_turn(m1, text)
    update: dict = {"m1": m1}
    if m1["stage"] == interview.ENDED:
        update["required_info"] = _required_info(state, m1)
        if m1["scenario"] == 3:
            update["reuse_plans"] = _reuse_plans(m1)
    return update
