"""需求訪談的一輪：哪些格子要問、記下回答、問下一題、在對話中彙整與確認。

一格＝一個子項（逐代碼的子項每個代碼一格），格子的代號 slot：整個案子的子項是 "purpose"，
逐代碼的是 "D-0902.composition"。訪談狀態存在工單的 m1（orchestrator/state.py 的 M1DialogueState）：
- answers：slot → 答案文字；「不知道」存 None（彙整標「待輔導人員確認」）
- asks：slot → 已經問了幾次仍沒答到；問滿 M1_MAX_ASKS_PER_SLOT 次記成不知道，往下一題
- stage：collecting（逐題問）→ confirming（彙整給使用者確認）→ ended
"""
import logging

from core import waste_codes
from core.llm import run_with_budget
from modules.m1_requirement.agents import extraction_agent, reply_agent
from modules.m1_requirement.config import settings
from modules.m1_requirement.field_schema import SCENARIO_SUB_ITEMS, SUB_ITEMS
from modules.m1_requirement.schemas import AgentResult

COLLECTING, CONFIRMING, ENDED = "collecting", "confirming", "ended"
# 確認階段輸入這些字（去掉前後空白）就定稿；其他文字視為修正
CONFIRM_WORDS = frozenset({"確認", "確定", "沒問題"})
RETRY_REPLY = "系統暫時無法處理這個回答，請再說一次。"
_BUDGET = {"per_attempt_timeout": settings.LLM_TIMEOUT_INTERACTIVE_SEC,
           "total_timeout": settings.LLM_TIMEOUT_INTERACTIVE_TOTAL_SEC}


def slot_key(sub_id: str, code: str | None) -> str:
    return f"{code}.{sub_id}" if code else sub_id


def slots(m1: dict) -> list[tuple[str, str | None]]:
    """這次訪談所有的格子 (子項, 代碼或 None)，依提問順序：
    排在逐代碼子項之前的案子層級子項 → 每個代碼一次問完它的逐代碼子項 → 其餘案子層級子項。"""
    items = SCENARIO_SUB_ITEMS[m1["scenario"]]
    per_code = [i for i in items if SUB_ITEMS[i]["per_code"]]
    first = items.index(per_code[0]) if per_code else len(items)
    head = [(i, None) for i in items[:first] if not SUB_ITEMS[i]["per_code"]]
    tail = [(i, None) for i in items[first:] if not SUB_ITEMS[i]["per_code"]]
    return head + [(i, c) for c in m1["codes"] for i in per_code] + tail


def next_slot(m1: dict) -> tuple[str, str | None] | None:
    return next((s for s in slots(m1) if slot_key(*s) not in m1["answers"]), None)


def waste_label(code: str | None) -> str:
    if code is None:
        return "這項廢棄物"
    name = waste_codes.name_for(code)
    return f"{code}（{name}）" if name else code


def question(slot: tuple[str, str | None]) -> str:
    sub_id, code = slot
    return SUB_ITEMS[sub_id]["question"].format(waste=waste_label(code))


def value(m1: dict, sub_id: str, code: str | None = None) -> str | None:
    return m1["answers"].get(slot_key(sub_id, code))


def summary(m1: dict) -> str:
    """彙整文字（程式組合，不經過 LLM）：案子層級的子項一行一項，逐代碼的子項依代碼分段。"""
    def line(sub_id, code):
        v = value(m1, sub_id, code)
        return f"- {SUB_ITEMS[sub_id]['label']}：{v if v else '待輔導人員確認'}"
    out = ["以下是這次訪談的整理："]
    out += [line(i, None) for i, c in slots(m1) if c is None]
    for code in m1["codes"]:
        out.append(f"\n{waste_label(code)}")
        out += [line(i, c) for i, c in slots(m1) if c == code]
    out.append("\n內容正確請輸入「確認」進入下一步；需要修改的話，直接告訴我要改哪裡。")
    return "\n".join(out)


def _extraction_prompt(m1: dict, text: str, asked: tuple[str, str | None] | None) -> str:
    keys = {slot_key(*s): s for s in slots(m1)}
    subs = "\n".join(f"- {i}: {SUB_ITEMS[i]['question'].format(waste='（該代碼）')}"
                     for i in SCENARIO_SUB_ITEMS[m1["scenario"]])
    on_file = "\n".join(f"- {k}: {v if v else '（不知道）'}" for k, v in m1["answers"].items() if k in keys) or "（尚無）"
    parts = [f"[子項]\n{subs}", f"[廢棄物代碼]\n{'、'.join(m1['codes'])}", f"[已記錄的回答]\n{on_file}"]
    if asked:
        parts.append(f"[剛問的子項]\n{asked[0]}（waste_code: {asked[1] or '無'}）：{question(asked)}")
    parts.append(f"[使用者訊息]\n{text}")
    return "\n\n".join(parts)


def apply_answers(m1: dict, result: AgentResult, asked: tuple[str, str | None] | None) -> list[str]:
    """記下這一輪的回答，回傳寫入的格子。逐代碼子項的代碼：agent 標的代碼有效就用它，
    否則只有一個代碼時用它、再否則用這一輪問的格子的代碼；都判斷不了就不記（之後會再問到）。"""
    valid = {slot_key(*s) for s in slots(m1)}
    written = []
    for a in result.answers:
        if a.sub_item_id not in SUB_ITEMS:
            continue
        code = None
        if SUB_ITEMS[a.sub_item_id]["per_code"]:
            codes = m1["codes"]
            code = a.waste_code if a.waste_code in codes else (
                codes[0] if len(codes) == 1 else (asked[1] if asked and asked[0] == a.sub_item_id else None))
        key = slot_key(a.sub_item_id, code)
        if key not in valid:
            continue
        # 直接取代：agent 依 sop/extract.md 規則 4 交出完整、最新的內容（補充＝已記內容＋新細節；矛盾＝只寫新的），
        # 程式分不出補充還是矛盾，所以不自己合併
        m1["answers"][key] = ((a.value or "").strip() or None) if a.status == "answered" else None
        written.append(key)
    return written


def _count_unanswered(m1: dict, asked: tuple[str, str | None], written: list[str]) -> None:
    """問的那一格沒答到就記一次；問滿就記成不知道，避免卡在同一題。"""
    key = slot_key(*asked)
    if key in written:
        return
    m1["asks"][key] = m1["asks"].get(key, 0) + 1
    if m1["asks"][key] >= settings.M1_MAX_ASKS_PER_SLOT:
        m1["answers"][key] = None


async def _reply(text: str, written: list[str], m1: dict, nxt: tuple[str, str | None]) -> str:
    recorded = "\n".join(f"- {k}: {m1['answers'][k] or '（不知道）'}" for k in written) or "（無）"
    prompt = f"[使用者訊息]\n{text}\n\n[這一輪記下的內容]\n{recorded}\n\n[下一題]\n{question(nxt)}"
    try:
        return (await run_with_budget(reply_agent, prompt, **_BUDGET)).output
    except Exception:
        # 回覆只是潤飾；失敗時直接問下一題，訪談不中斷
        logging.warning("reply_agent failed; asking the next question verbatim", exc_info=True)
        return question(nxt)


async def prefill(m1: dict, text: str) -> None:
    """先從使用者的第一句話擷取已經回答的子項，訪談時就不再問。
    只記「有回答」的格子：第一句話不會說「不知道」，擷取誤標 unknown 時不記，之後照樣會問到。
    全部格子都有答案時直接進確認階段；擷取失敗只記錄，訪談照常從第一題開始。"""
    try:
        result = (await run_with_budget(extraction_agent, _extraction_prompt(m1, text, None), **_BUDGET)).output
    except Exception:
        logging.warning("extraction_agent failed on the first message; starting the interview normally", exc_info=True)
        return
    result.answers = [a for a in result.answers if a.status == "answered"]
    apply_answers(m1, result, None)
    if next_slot(m1) is None:
        m1["stage"] = CONFIRMING
        m1["reply"] = summary(m1)


async def process_turn(m1: dict, text: str) -> None:
    """處理使用者的一則訊息，更新 m1（含 m1["reply"]：要顯示給使用者的回覆）。"""
    if m1["stage"] == CONFIRMING and text.strip() in CONFIRM_WORDS:
        m1["stage"] = ENDED
        m1["reply"] = "已確認，接下來進入下一個模組。"
        return
    asked = next_slot(m1) if m1["stage"] == COLLECTING else None
    try:
        result = (await run_with_budget(extraction_agent, _extraction_prompt(m1, text, asked), **_BUDGET)).output
    except Exception:
        logging.exception("extraction_agent failed")
        m1["reply"] = RETRY_REPLY
        return
    written = apply_answers(m1, result, asked)
    if asked:
        _count_unanswered(m1, asked, written)
    nxt = next_slot(m1)
    if nxt is None:
        m1["stage"] = CONFIRMING
        m1["reply"] = summary(m1)
    else:
        m1["reply"] = await _reply(text, written, m1, nxt)
