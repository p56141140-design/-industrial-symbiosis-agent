"""提案 → 交接格式的 TechCandidate：來源由程式補，不讓 LLM 產生 Source。

agent 只能在 evidence 填網址與引句；程式只採用這一題搜尋紀錄中「通過過濾」的網址（標 web_search，引句放 excerpt），
其他網址（編造的、被過濾掉的）一律丟掉；一個都沒有時標 llm_inference（fallback）。
一條證據一筆來源，標出它支持哪一句（claim）與 ⑥ 的判斷（evidence_checks 與 p.evidence 一一對應；子專案 2 追加）。
"""
from typing import TYPE_CHECKING

from core.contracts import EvidenceCheck, GroundingStatus, Source, TechCandidate
from modules.m3_tech_feasibility.schemas import ProposedTech
from tools.web_search import SearchLog

if TYPE_CHECKING:                     # ⑥ 間接匯入 ③ 的 agents，執行時匯入會循環
    from modules.m6_grounding.check import GroundedTech


def inference_source(reference: str) -> Source:
    """沒有可用網址時的來源：LLM 推論（reference 寫版本與實際回答的模型，⑥ 與報告看得出出處）。"""
    return Source(source_type="llm_inference", reference=reference)


def to_candidates(gs: list["GroundedTech"], log: SearchLog, fallback: Source) -> list[TechCandidate]:
    """⑥ 檢查過的各項 → 交接格式（帶上狀態與逐條判斷）。"""
    return [to_candidate(g.tech, log, fallback, g.status, g.evidence_checks, g.application_check) for g in gs]


def to_candidate(p: ProposedTech, log: SearchLog, fallback: Source, grounding: GroundingStatus | None = None,
                 evidence_checks: list[EvidenceCheck | None] | None = None,
                 application_check: EvidenceCheck | None = None) -> TechCandidate:
    kept = log.kept_urls()
    checks = evidence_checks or [None] * len(p.evidence)
    first = {}                                     # （網址, 引句, 說法）→ 判斷；先配對再過濾，判斷才不會錯位
    for e, check in zip(p.evidence, checks):
        if e.url in kept:
            first.setdefault((e.url, e.quote, e.claim), check)
    sources = [Source(source_type="web_search", reference=u, excerpt=q, claim=c, check=k)
               for (u, q, c), k in first.items()] or [fallback]
    return TechCandidate(tech_name=p.tech_name, application=p.application, replaced_material=p.replaced_material,
                         reason=p.reason, sources=sources, grounding=grounding, application_check=application_check)
