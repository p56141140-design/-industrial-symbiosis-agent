"""模組 ⑥ 退回 ③ 的共用流程（辯論提供「提案者」Proposer）。

比喻：品管（⑥）驗貨並請修正員補件一次後，仍查不到來源支持的主線項目，退回給原本的設計部門（③）重新提案一次；
新提案同樣經過品管的完整流程（第一輪 → 修正 1 次 → 驗收），仍不合格就留著，不再退回。
- 退回條件：主線項目最後狀態是 FAILED（沒有來源支持）；全文無法取得、未檢查（None）不退回；E 的替代路線不退回
- 給提案者的資訊：被退回項目（技術、用途、⑥ 的判斷與說明）、其他主線項目（鎖定、不能再提；不含替代路線）、不能再用的用途、最多提幾項
- 程式只擋字面相同的用途（normalize 後比對）；意思相同但字面不同的由提示詞約束
- 新提案依序填回被退回的位置；比被退回的少時，多出的位置保留原本的項目
- 退回期間新增的紀錄都標 phase="return"（依紀錄長度切分，提案者不需要知道階段），eval 才能分開算第一次與退回的指標與成本
"""
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from core import progress
from modules.m3_tech_feasibility.config import settings
from modules.m3_tech_feasibility.schemas import CodeTrace, ProposedTech, RunStats, WasteInput
from modules.m6_grounding.check import GroundedTech, GroundingOptions, grounded
from modules.m6_grounding.quotes import normalize
from tools.web_search import SearchBudget

FAILED = "沒有來源支持"
RETURN_PHASE = "return"

# 退回期間會新增紀錄的 CodeTrace 欄位（list[dict]）
_MARKED_FIELDS = ("transcript", "failures", "removals", "grounding")


@dataclass
class ReturnRequest:
    """交給提案者的退回內容：failed 與 notes 一一對應（⑥ 的判斷與說明）；kept 是鎖定、不能再提的其他主線項目
    （不含 E 的替代路線）；banned 是不能再用的用途（被退回＋其他主線項目）；slots 是最多提幾項（＝被退回的項數）。"""
    failed: list[ProposedTech]
    notes: list[str]
    kept: list[ProposedTech]
    banned: list[str]
    slots: int


# 提案者：收到退回內容與這次退回專用的新搜尋額度，回傳新提案（不需要先過濾用途，程式會擋）
Proposer = Callable[[ReturnRequest, SearchBudget], Awaitable[list[ProposedTech]]]


@dataclass
class ReturnOutcome:
    """退回的結果：results 是最後交出的（被退回的位置換成新提案）；
    slots 是被換掉的位置 → 新提案在 new 中的編號；new 是交給 ⑥ 的新提案（已擋掉禁用用途、最多 slots 項）。"""
    results: list[GroundedTech]
    slots: dict[int, int]
    new: list[ProposedTech]


def judgment_note(entry: dict) -> str:
    """trace.grounding 的一筆 → 給提案者看的 ⑥ 判斷：有驗收輪用驗收輪（修正後仍不支持的原因），否則用第一輪。"""
    rec = entry.get("second") or entry.get("first")
    if rec is None:
        parts = ["原本沒有任何證據"]
    else:
        parts = [f"用途：{rec.get('application_check')}"]
        parts += [f"證據 {k}（{e['claim']}）：{c}"
                  for k, (e, c) in enumerate(zip(rec.get("evidence") or [], rec.get("evidence_checks") or []), 1)]
        if rec.get("uncovered_sentences"):
            parts.append(f"理由中沒有附證據的句子：{'、'.join(rec['uncovered_sentences'])}")
        explanation = (rec.get("verdict") or {}).get("explanation")
        if explanation:
            parts.append(f"說明：{explanation}")
    if not entry.get("repaired"):
        parts.append("修正 agent 沒有交出修正版")
    return "；".join(parts)


def _screen(new: list[ProposedTech], banned: list[str], slots: int) -> tuple[list[ProposedTech], list[str]]:
    """擋掉和禁用用途字面相同（normalize 後）或彼此重複的新提案，再取前 slots 項；回傳（留下的, 丟掉的用途）。"""
    seen = {normalize(a) for a in banned}
    kept, dropped = [], []
    for p in new:
        key = normalize(p.application)
        if key in seen:
            dropped.append(p.application)
            continue
        seen.add(key)
        kept.append(p)
    return kept[:slots], dropped


def _mark(trace: CodeTrace, starts: dict[str, int], log_start: int) -> None:
    for name, start in starts.items():
        for entry in getattr(trace, name)[start:]:
            entry["phase"] = RETURN_PHASE
    for rec in trace.log.records[log_start:]:
        rec.phase = RETURN_PHASE


def _token_delta(before: dict[str, tuple[int, int]], after: dict[str, tuple[int, int]]) -> dict[str, dict[str, int]]:
    out = {}
    for role, (inp, outp) in after.items():
        b_in, b_out = before.get(role, (0, 0))
        if inp - b_in or outp - b_out:
            out[role] = {"input": inp - b_in, "output": outp - b_out}
    return out


async def ground_with_return(w: WasteInput, props: list[ProposedTech], n_main: int, stats: RunStats, trace: CodeTrace,
                             grounding: GroundingOptions | None, proposer: Proposer | None) -> ReturnOutcome:
    """⑥ 檢查全部 props（前 n_main 項是主線，其餘是 E 的替代路線），主線中沒有來源支持的退回提案者一次。
    grounding 或 proposer 為 None（單元測試、不退回的情境）時只檢查不退回。提案者或新提案的檢查失敗時不讓整題失敗：
    保留第一次的結果，錯誤類型記進 trace.returns["error"]。"""
    trace.proposed = [p.model_dump() for p in props]           # ⑥ 會改動證據，先存下原本的提案
    g_start = len(trace.grounding)
    progress.report("來源檢查")
    first = await grounded(w, props, stats, trace, grounding)
    entries = trace.grounding[g_start:]                       # ground() 每項一筆、順序與 props 相同
    positions = [i for i in range(min(n_main, len(first))) if first[i].status == FAILED]
    if not positions or grounding is None or proposer is None or settings.M3_MAX_RETURNS < 1:
        return ReturnOutcome(results=first, slots={}, new=[])

    # 鎖定與禁用只算主線：替代路線本來就可能和主線的產品重複，新提案也可以把替代路線的產品升上主線
    others = [i for i in range(min(n_main, len(first))) if i not in positions]
    req = ReturnRequest(
        failed=[first[i].tech for i in positions],
        notes=[judgment_note(entries[i]) if i < len(entries) else "" for i in positions],
        kept=[first[i].tech for i in others],
        banned=[first[i].tech.application for i in [*positions, *others]],
        slots=len(positions),
    )
    starts = {name: len(getattr(trace, name)) for name in _MARKED_FIELDS}
    log_start, cost_start = len(trace.log.records), stats.snapshot()
    returns: dict = {"slots": req.slots, "positions": positions, "failed_apps": [t.application for t in req.failed],
                     "new_apps": [], "new_status": [], "dropped": [], "searches": 0, "tokens": {}, "error": None}
    new: list[ProposedTech] = []
    new_results: list[GroundedTech] = []
    try:
        progress.report("退回重新提案")
        proposed = await proposer(req, SearchBudget(settings.M3_RETURN_SEARCH_QUOTAS))
        new, returns["dropped"] = _screen(proposed, req.banned, req.slots)
        returns["new_apps"] = [p.application for p in new]
        progress.report("來源檢查（新提案）")
        new_results = await grounded(w, new, stats, trace, grounding)
    except Exception as exc:
        logging.exception("m3 return failed (code=%s, process=%s)", w.waste_code, w.process_code)
        returns["error"] = type(exc).__name__
        new, new_results = [], []

    results, slots = list(first), {}
    for k, (pos, g) in enumerate(zip(positions, new_results)):
        results[pos], slots[pos] = g, k
    _mark(trace, starts, log_start)
    returns["new_status"] = [g.status for g in new_results]
    returns["searches"] = len(trace.log.records) - log_start
    returns["tokens"] = _token_delta(cost_start, stats.snapshot())
    trace.returns = returns
    return ReturnOutcome(results=results, slots=slots, new=new)
