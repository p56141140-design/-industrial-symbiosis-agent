"""模組 ⑥ 的來源判斷（子專案 2；docs/建置紀錄/模組6建置.md G2）：同一題的所有項目一次呼叫，逐項判斷用途、逐條判斷證據。

比喻：查核員對照每句話和它附的原文，只打勾或打叉、寫評語，不幫忙改（改的是修正 agent）。
- 模型：M6_JUDGE_MODEL（預設和 eval 評分器相同）
- 用途與每條證據各自回答支持／不支持；沒有全文段落且摘要找不到依據時答「摘要找不到依據」（之後抓那條證據網址的全文再判斷）
- 另列理由中沒有任何證據說法對應的句子（逐字抄理由，程式檢查真的出自理由）
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from core.contracts import EvidenceCheck
from core.llm import role_model
from modules.m3_tech_feasibility.agents import run_role, structured
from modules.m3_tech_feasibility.prompts import read_sop, waste_block, with_common_sop
from modules.m3_tech_feasibility.schemas import CodeTrace, M3Deps, ProposedTech, RunStats, WasteInput
from modules.m6_grounding.config import settings
from modules.m6_grounding.quotes import MIN_QUOTE_CHARS, normalize
from tools.web_search import SearchBudget

_SOP_DIR = Path(__file__).resolve().parent / "sop"


def sop_prompt(manual: str) -> str:
    """共用守則＋模組 6 的手冊。"""
    return with_common_sop(read_sop(_SOP_DIR / manual))


SYSTEM_PROMPT = sop_prompt("judge.md")


@dataclass
class CheckItem:
    """要檢查的一項：idx 從 1 起；snippets＝每個證據網址在這一題的搜尋摘要；passages＝網址 → 這個網址全文挑出的段落（後備時才有）。"""
    idx: int
    tech: ProposedTech
    snippets: dict[str, list[str]]
    passages: dict[str, list[str]] = field(default_factory=dict)


JudgeAnswer = Literal["支持", "不支持", "摘要找不到依據"]


class EvidenceVerdict(BaseModel):
    evidence_no: int = Field(description="證據編號（與輸入相同，從 1 起）")
    verdict: JudgeAnswer = Field(description="這條證據的原文是否支持它的說法中事實的部分（說法裡的提醒與但書不算）；"
                                                  "摘要找不到依據只在沒有全文段落時")


class ItemVerdict(BaseModel):
    item: int = Field(description="項目編號（與輸入相同）")
    application: JudgeAnswer = Field(description="用途（這種廢棄物或其成分能做成這個產品）是否有原文支持：原文直接寫到，"
                                                "或類比（原文寫另一種材料或需要的成分，且這一項有依據顯示這種廢棄物含有該成分）")
    evidence_verdicts: list[EvidenceVerdict] = Field(description="每條證據的判斷，每個證據編號剛好一次")
    # 必填：省略時不能被當成「每一句都有證據」
    uncovered_sentences: list[str] = Field(
        description="理由中沒有任何一條證據的說法對應的句子（提醒與但書不列入），逐字抄理由；每一句都有對應時為空清單")
    explanation: str = Field(min_length=1, description="哪些有支持、哪些沒有、原文缺了什麼（交給修正 agent 當意見）")


@dataclass
class RoundResult:
    """一項在一輪判斷（含全文後備）的結果：outcome 為整項的結果；evidence_checks 與 item.tech.evidence 一一對應；
    item 含這一輪用到的全文段落；verdict 為這一輪最後一次判斷（說明交給修正 agent）；
    uncovered_sentences 取同一次判斷（理由中未附證據的句子）。"""
    outcome: Literal["支持", "不支持", "全文無法取得"]
    item: CheckItem
    verdict: ItemVerdict | None
    evidence_checks: list[EvidenceCheck]
    application_check: EvidenceCheck
    uncovered_sentences: list[str] = field(default_factory=list)


class JudgeOutput(BaseModel):
    items: list[ItemVerdict]


judge_agent = Agent(role_model(settings.M6_JUDGE_MODEL), deps_type=M3Deps,
                    output_type=structured(settings.M6_JUDGE_MODEL, JudgeOutput), system_prompt=SYSTEM_PROMPT, retries=2)


@judge_agent.output_validator
def _every_item_once(ctx: RunContext[M3Deps], out: JudgeOutput) -> JudgeOutput:
    """每個項目剛好回答一次、每項的每條證據剛好回答一次（漏答、重複、編號超出都要求重答）。"""
    got = [v.item for v in out.items]
    want = sorted(int(i) for i in ctx.deps.allowed_ids)
    if sorted(got) != want:
        raise ModelRetry(f"每個項目都要剛好回答一次，編號必須是 {want}；你回答的編號是 {got}")
    for v in out.items:
        ev_got, ev_want = sorted(e.evidence_no for e in v.evidence_verdicts), list(range(1, ctx.deps.evidence_counts[v.item] + 1))
        if ev_got != ev_want:
            raise ModelRetry(f"第 {v.item} 項的每條證據都要剛好回答一次，證據編號必須是 {ev_want}；你回答的是 {ev_got}")
        reason = normalize(ctx.deps.reasons.get(v.item, ""))
        # 空白或很短的片段（例如「。」）一定「出現在理由裡」，不擋會讓沒問題的項目被判不支持；門檻沿用引句的最短長度
        if short := [s for s in v.uncovered_sentences if len(normalize(s)) < MIN_QUOTE_CHARS]:
            raise ModelRetry(f"第 {v.item} 項的 uncovered_sentences 要整句抄理由（至少 {MIN_QUOTE_CHARS} 個字）；"
                             f"沒有未附證據的句子時填空清單 []；這些太短：{short}")
        if made_up := [s for s in v.uncovered_sentences if normalize(s) not in reason]:
            raise ModelRetry(f"第 {v.item} 項的 uncovered_sentences 要逐字抄理由中的句子；這些不在理由裡：{made_up}")
    return out


def item_head(it: CheckItem) -> list[str]:
    """一項的開頭（判斷與修正的提示詞共用）：技術、用途、理由。"""
    t = it.tech
    return [f"第 {it.idx} 項｜技術：{t.tech_name}｜用途：{t.application}｜理由：{t.reason}"]


def source_lines(snippets: dict[str, list[str]], passages: dict[str, list[str]]) -> list[str]:
    """一項的原文：每個網址的搜尋摘要，以及全文挑出的段落（判斷與修正的提示詞共用）。"""
    return ([f"  [摘要] {url}：{s}" for url, snips in snippets.items() for s in snips]
            + [f"  [全文段落] {url}：{p}" for url, ps in passages.items() for p in ps])


def build_judge_prompt(w: WasteInput, items: list[CheckItem]) -> str:
    blocks = [waste_block(w), "[要檢查的項目]"]
    for it in items:
        lines = item_head(it)
        lines += [f"  - 證據 {k}：{e.claim}｜網址：{e.url}｜引句：「{e.quote}」"
                  for k, e in enumerate(it.tech.evidence, 1)] or ["  - （沒有證據）"]
        lines += source_lines(it.snippets, it.passages)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n\n逐項判斷用途、逐條判斷證據是否有原文支持，並列出理由中未附證據的句子（規則見操作手冊）。"


async def judge(w: WasteInput, items: list[CheckItem], stats: RunStats, trace: CodeTrace) -> dict[int, ItemVerdict]:
    """一次呼叫判斷全部項目；回傳 {項目編號: 判斷}。"""
    deps = M3Deps(role="judge", budget=SearchBudget({}), log=trace.log, allowed_ids={str(it.idx) for it in items},
                  evidence_counts={it.idx: len(it.tech.evidence) for it in items},
                  reasons={it.idx: it.tech.reason for it in items})
    r = await run_role(judge_agent, build_judge_prompt(w, items), deps, stats, role="judge", failures=trace.failures)
    return {v.item: v for v in r.output.items}
