"""模組 ⑥ 的來源檢查與修正流程（子專案 2；docs/建置紀錄/模組6建置.md 流程、G2 狀態規則表）：③ 交出結果前，對每個代碼呼叫 ground()。

流程（每一輪的判斷都是同一題所有項目一次呼叫）：
1. 程式拿掉錯的證據（網址不是這一題搜尋到的、引句不在摘要裡），合併完全相同的證據（修正版也是）；沒有任何證據的項目直接送修正
2. ⑥ 逐條判斷（用途與每條證據各自判斷）；「摘要找不到依據」的證據抓它網址的全文（用途則抓這一項全部網址；依網址快取、
   同一輪同一個網址只抓一次）、挑相關段落後再判斷一次；「不支持」只在看過所有相關全文後才下，需要的全文有抓不到的 → 全文無法取得
   ⑥ 另列理由中未附證據的句子；有這種句子的項目整項不支持
3. 不支持、全文無法取得、沒有證據的項目 → 修正 agent（一次處理）
4. ⑥ 驗收修正後的項目（同第 2 步，不再修正）
5. 狀態與交出的版本依狀態規則表（final_status；使用者 2026-10-27 決定）：第一次支持＝通過；修正後支持＝修正後通過（交修正版）；
   第一輪全文無法取得、修正沒成功＝全文無法取得（交原本的）；第一輪不支持或沒有證據、修正版全文無法取得＝全文無法取得（交修正版，
   網址與狀態一致）；其他＝沒有來源支持（交原本的）
判斷或修正的呼叫失敗時不讓整題失敗：判斷失敗 → 這一題的項目不標狀態（None）；修正失敗 → 當作沒修成；
驗收失敗 → 修正過的項目不採用修正版、狀態用第一輪的結果（原本的版本第一輪判斷過；紀錄寫 second_error）。
"""
import dataclasses
import logging
from collections.abc import Callable
from dataclasses import dataclass

from core.contracts import EvidenceCheck, GroundingStatus
from core.embeddings import embed
from modules.m3_tech_feasibility.schemas import CodeTrace, ProposedTech, RunStats, WasteInput, dedup_evidence
from modules.m6_grounding.fulltext import FulltextCache, get_fulltext, tavily_extract, top_passages
from modules.m6_grounding.judge import CheckItem, ItemVerdict, RoundResult, judge
from modules.m6_grounding.quotes import strip_bad_evidence
from modules.m6_grounding.repair import repair
from tools.web_search import SearchFn, tavily_search


@dataclass
class GroundedTech:
    """一項的檢查結果：交出的版本、最後狀態，與交出版本最後一次的逐條判斷（evidence_checks 與 tech.evidence 一一對應）。"""
    tech: ProposedTech
    status: GroundingStatus | None
    evidence_checks: list[EvidenceCheck | None]
    application_check: EvidenceCheck | None


def final_status(first: str | None, repaired: bool, second: str | None,
                 second_error: bool) -> tuple[GroundingStatus | None, bool]:
    """狀態規則表：（第一輪的結果（沒有證據為 None）, 有沒有修正版, 驗收的結果, 驗收失敗）→（最後狀態, 是否交出修正版）。"""
    if first == "支持":
        return "通過", False
    if repaired and second_error:
        # 修正版沒被驗收過：不採用；交出的原本版本第一輪判斷過，狀態照第一輪（標未檢查會丟掉「原本不支持」的資訊）
        repaired, second = False, None
    if repaired and second == "支持":
        return "修正後通過", True
    if first == "全文無法取得":
        return "全文無法取得", False              # 修正版不支持或也抓不到全文：留原本的網址（使用者規則 1、3）
    if repaired and second == "全文無法取得":
        return "全文無法取得", True               # 原本不支持或沒有證據：交修正版，網址與狀態一致
    return "沒有來源支持", False


@dataclass
class GroundingOptions:
    """檢查需要的外部服務（測試換成假的）：全文快取、修正 agent 的搜尋、Tavily Extract、embedding。"""
    cache: FulltextCache
    search: SearchFn = tavily_search
    extract: Callable = tavily_extract
    embed_fn: Callable = embed


def _items(techs: dict[int, ProposedTech], trace: CodeTrace) -> list[CheckItem]:
    """每項的證據網址與摘要；同一個網址在不同次搜尋的相同摘要只留一份（⑥、修正 agent、紀錄共用；審查 Minor 6）。"""
    return [CheckItem(idx=i, tech=t, snippets={u: list(dict.fromkeys(trace.log.snippets_for(u))) for u in t.source_urls})
            for i, t in techs.items()]


def _claim_check(checks: list[EvidenceCheck]) -> EvidenceCheck:
    """一句說法的結果：有任何一條證據支持 → 支持；否則有全文無法取得 → 全文無法取得；否則不支持。
    同一句說法多附一個較弱的來源，不該比只附好來源更吃虧。"""
    if "支持" in checks:
        return "支持"
    return "全文無法取得" if "全文無法取得" in checks else "不支持"


def item_outcome(application_check: EvidenceCheck, evidence_checks: list[EvidenceCheck], claims: list[str],
                 uncovered: list[str] = ()) -> str:
    """整項的結果，以說法為單位（說法文字去掉前後空白後相同算同一句）：理由有未附證據的句子、用途或任何一句說法不支持
    → 不支持；否則有全文無法取得 → 全文無法取得；否則支持。"""
    if uncovered:
        return "不支持"
    by_claim: dict[str, list[EvidenceCheck]] = {}
    for c, k in zip(claims, evidence_checks):
        by_claim.setdefault(c.strip(), []).append(k)
    checks = [application_check, *(_claim_check(v) for v in by_claim.values())]
    if "不支持" in checks:
        return "不支持"
    return "全文無法取得" if "全文無法取得" in checks else "支持"


def _record(r: RoundResult) -> dict:
    return {"outcome": r.outcome, "verdict": r.verdict.model_dump() if r.verdict else None,
            "fulltext_used": bool(r.item.passages) or "全文無法取得" in [r.application_check, *r.evidence_checks],
            "reason": r.item.tech.reason,              # 人工校準「理由涵蓋」要看理由全文
            "evidence": [e.model_dump() for e in r.item.tech.evidence], "snippets": r.item.snippets,
            "passages": r.item.passages, "evidence_checks": r.evidence_checks, "application_check": r.application_check,
            "uncovered_sentences": r.uncovered_sentences}


def _answers(v: ItemVerdict) -> tuple[str, list[str]]:
    """（用途, 各條證據）的回答；證據依編號排好。"""
    return v.application, [e.verdict for e in sorted(v.evidence_verdicts, key=lambda e: e.evidence_no)]


def _settle(answer: str, again: str | None, needed: list[str], fetched: set[str], reread: bool) -> EvidenceCheck:
    """一條證據（或用途）的最後判斷：再判斷時看過它網址的全文（reread）就用再判斷的結果；
    沒看過全文、第一次就有結論的照用；摘要找不到依據而沒有支持時，需要的網址全部抓到才算不支持，否則全文無法取得。"""
    if answer != "摘要找不到依據" and not reread:
        return answer
    if again == "支持":
        return "支持"
    if answer != "摘要找不到依據":
        return "不支持"                              # 看過全文仍沒有支持（再判斷答摘要找不到依據也算不支持）
    return "不支持" if needed and all(u in fetched for u in needed) else "全文無法取得"


async def _judge_round(w: WasteInput, items: list[CheckItem], stats: RunStats, trace: CodeTrace,
                       opts: GroundingOptions) -> dict[int, RoundResult]:
    """判斷一輪（含全文後備）。回傳 {編號: 這一輪的結果}。"""
    verdicts = await judge(w, items, stats, trace)
    texts: dict[str, str | None] = {}                # 同一輪同一個網址只抓一次
    fetched_by: dict[int, set[str]] = {}             # 編號 → 抓到全文的網址
    retry = []
    for it in items:
        app, evs = _answers(verdicts[it.idx])
        if app == "摘要找不到依據":
            urls = list(it.tech.source_urls)
        else:
            urls = list(dict.fromkeys(e.url for e, a in zip(it.tech.evidence, evs) if a == "摘要找不到依據"))
        if not urls:
            continue
        for u in urls:
            if u not in texts:
                texts[u] = await get_fulltext(u, opts.cache, extract=opts.extract)
        fetched_by[it.idx] = {u for u in urls if texts[u]}
        passages = {}
        for u in [u for u in urls if texts[u]]:
            query = "；".join([it.tech.application, *(e.claim for e in it.tech.evidence if e.url == u)])
            passages[u] = await top_passages(texts[u], query, embed_fn=opts.embed_fn)
        if passages:
            retry.append(dataclasses.replace(it, passages=passages))
    again = await judge(w, retry, stats, trace) if retry else {}
    used = {it.idx: it for it in retry}
    out = {}
    for it in items:
        app, evs = _answers(verdicts[it.idx])
        a_app, a_evs = _answers(again[it.idx]) if it.idx in again else (None, [None] * len(evs))
        fetched = fetched_by.get(it.idx, set())
        passages = used[it.idx].passages if it.idx in used else {}
        ev_checks = [_settle(a, b, [e.url], fetched, e.url in passages) for e, a, b in zip(it.tech.evidence, evs, a_evs)]
        app_check = _settle(app, a_app, list(it.tech.source_urls), fetched, bool(passages))
        last = again.get(it.idx, verdicts[it.idx])
        out[it.idx] = RoundResult(
            outcome=item_outcome(app_check, ev_checks, [e.claim for e in it.tech.evidence], last.uncovered_sentences),
            item=used.get(it.idx, it), verdict=last, evidence_checks=ev_checks, application_check=app_check,
            uncovered_sentences=list(last.uncovered_sentences))
    return out


async def ground(w: WasteInput, techs: list[ProposedTech], stats: RunStats, trace: CodeTrace,
                 opts: GroundingOptions) -> list[GroundedTech]:
    """檢查並修正一個代碼的所有項目；回傳每項的檢查結果，順序與輸入相同。"""
    if not techs:
        return []
    for t in techs:
        strip_bad_evidence(t, trace.log)
        t.evidence = dedup_evidence(t.evidence)     # 同一條證據寫兩次只判一次，判斷才不會一次支持、一次不支持
    originals = dict(enumerate(techs, 1))
    items = _items(originals, trace)
    try:
        judged = [it for it in items if it.tech.evidence]
        first_rounds = await _judge_round(w, judged, stats, trace, opts) if judged else {}
    except Exception as exc:
        logging.warning("m6 judge failed (code=%s): %s", w.waste_code, type(exc).__name__)
        trace.grounding += [{"item": i, "tech_name": t.tech_name, "application": t.application, "first": None,
                             "repaired": False, "second": None, "final": None, "error": type(exc).__name__}
                            for i, t in originals.items()]
        return [_unchecked(t) for t in techs]

    first = {i: _record(r) for i, r in first_rounds.items()}
    to_fix = [it for it in items if first.get(it.idx, {}).get("outcome") != "支持"]
    fixed: dict[int, ProposedTech] = {}
    if to_fix:
        try:
            fixed = await repair(w, to_fix, {it.idx: first_rounds.get(it.idx) for it in to_fix}, stats, trace, opts.search)
            fixed = {i: t.model_copy(update={"evidence": dedup_evidence(t.evidence)}) for i, t in fixed.items()}
        except Exception as exc:
            logging.warning("m6 repair failed (code=%s): %s", w.waste_code, type(exc).__name__)
    second_rounds: dict[int, RoundResult] = {}
    second_error = None
    if fixed:
        try:
            second_rounds = await _judge_round(w, _items(fixed, trace), stats, trace, opts)
        except Exception as exc:
            logging.warning("m6 re-judge failed (code=%s): %s", w.waste_code, type(exc).__name__)
            second_error = type(exc).__name__

    second = {i: _record(r) for i, r in second_rounds.items()}
    results = []
    for i, t in originals.items():
        f, sec = first.get(i), second.get(i)
        status, use_fixed = final_status(f and f["outcome"], i in fixed, sec and sec["outcome"], bool(second_error))
        last = second_rounds.get(i) if use_fixed else first_rounds.get(i)
        tech = fixed[i] if use_fixed else t
        g = _unchecked(tech, status)
        if last:                                     # 沒有證據時沒有逐條判斷；驗收失敗時顯示第一輪對原本版本的判斷
            g = GroundedTech(tech, status, last.evidence_checks, last.application_check)
        results.append(g)
        trace.grounding.append({"item": i, "tech_name": t.tech_name, "application": t.application, "first": f,
                                "repaired": i in fixed, "second": sec, "final": status,
                                "delivered": "repaired" if use_fixed else "original",
                                "checks": {"application": g.application_check, "evidence": g.evidence_checks,
                                           "uncovered": last.uncovered_sentences if last else None},
                                **_fix_record(t, f, fixed.get(i)),
                                **({"second_error": second_error} if i in fixed and second_error else {})})
    return results


def _fix_record(original: ProposedTech, first: dict | None, fixed: ProposedTech | None) -> dict:
    """有修正版的項目記下修正版的理由與證據（驗收失敗、沒被採用時也記），eval 才算得出修正 agent 刪改了幾句、補了幾個網址。
    原本的理由與網址在 first 紀錄裡；項目原本沒有證據時沒有 first，另記 original。"""
    if fixed is None:
        return {}
    rec: dict = {"fix": {"reason": fixed.reason, "evidence": [e.model_dump() for e in fixed.evidence]}}
    if first is None:
        rec["original"] = {"reason": original.reason, "evidence": [e.model_dump() for e in original.evidence]}
    return rec


def _unchecked(t: ProposedTech, status: GroundingStatus | None = None) -> GroundedTech:
    return GroundedTech(t, status, [None] * len(t.evidence), None)


async def grounded(w: WasteInput, props: list[ProposedTech], stats: RunStats, trace: CodeTrace,
                   opts: GroundingOptions | None) -> list[GroundedTech]:
    """③ 交出前呼叫：opts 為 None 時不檢查（狀態與判斷都是 None；單元測試用），否則 ground()。"""
    if opts is None:
        return [_unchecked(p) for p in props]
    return await ground(w, props, stats, trace, opts)
