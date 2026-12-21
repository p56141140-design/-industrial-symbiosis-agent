"""模組 ⑥ 的修正 agent（子專案 2；docs/建置紀錄/模組6建置.md G4）：三個版本共用，把沒通過的項目的理由與證據改成有來源支持的版本。

比喻：返修站——退回的零件不回原生產線，由同一個返修站處理；只換螺絲（理由與證據），不換零件本身（技術名稱、用途）。
- 模型：M6_REPAIR_MODEL（Claude Sonnet 5.5，和 ⑥ 不同家）；每題 M6_REPAIR_SEARCHES 次搜尋，同一題要修的項目共用
- 輸出格式只有理由與證據，結構上就改不了技術名稱、用途（apply_repair 只套用這兩個欄位）
- 引句同樣由 m3 的 run_role 當場檢查（錯的請它改一次，仍錯就拿掉）
- 漏答的項目：還有重試就要它補答；最後一次接受不完整的答案（不讓已修好的項目一起作廢），漏答記進 trace.failures
- 看得到 ⑥ 對用途與每條證據的判斷、第一輪抓到的全文段落；全文抓不到的證據另附固定提示（子專案 2 追加）
"""
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from core.llm import role_model
from modules.m3_tech_feasibility.agents import add_search_tool, run_role, structured
from modules.m3_tech_feasibility.prompts import waste_block
from modules.m3_tech_feasibility.schemas import CodeTrace, Evidence, M3Deps, ProposedTech, RunStats, WasteInput
from modules.m6_grounding.config import settings
from modules.m6_grounding.judge import CheckItem, RoundResult, item_head, source_lines, sop_prompt
from tools.web_search import SearchBudget, SearchFn

ROLE = "repair"
# 全文抓不到的證據附這一句（使用者 2026-10-27 決定）
PAYWALL_NOTE = "（這條證據的網址抓不到全文，可能是付費期刊；請改找摘要就直接寫到、或抓得到全文的來源）"


class RepairedItem(BaseModel):
    item: int = Field(description="項目編號（與輸入相同）")
    reason: str = Field(min_length=1, description="改寫後的理由")
    evidence: list[Evidence] = Field(default_factory=list, description="理由每一句說法的證據（說法、網址、逐字引句）")
    gave_up: bool = Field(default=False, description="找不到任何支持原本用途的來源時為 true")


class RepairOutput(BaseModel):
    items: list[RepairedItem]


repair_agent = add_search_tool(Agent(
    role_model(settings.M6_REPAIR_MODEL), deps_type=M3Deps,
    output_type=structured(settings.M6_REPAIR_MODEL, RepairOutput),
    system_prompt=sop_prompt("repair.md").replace("{max_searches}", str(settings.M6_REPAIR_SEARCHES)), retries=2,
))


def _missing(deps: M3Deps, out: RepairOutput) -> list[int]:
    return sorted(set(int(i) for i in deps.allowed_ids) - {fix.item for fix in out.items})


@repair_agent.output_validator
def _every_item_answered(ctx: RunContext[M3Deps], out: RepairOutput) -> RepairOutput:
    """每個要修的項目都要回答（放棄也要回答 gave_up）；最後一次重試時接受不完整的答案（審查 Minor 2）。"""
    if (missing := _missing(ctx.deps, out)) and ctx.retry < ctx.max_retries:
        raise ModelRetry(f"每個要修正的項目都要回答（找不到來源就填 gave_up）；你漏了第 {missing} 項")
    return out


def build_repair_prompt(w: WasteInput, items: list[CheckItem], results: dict[int, RoundResult | None]) -> str:
    blocks = [waste_block(w), "[要修正的項目]"]
    for it in items:
        t, r = it.tech, results.get(it.idx)
        lines = item_head(it)
        if r:
            lines.append(f"  - 用途：⑥：{r.application_check}")
            if r.uncovered_sentences:
                lines.append("  - 理由中沒有證據的句子：" + "、".join(f"「{s}」" for s in r.uncovered_sentences))
        for k, e in enumerate(t.evidence, 1):
            check = r.evidence_checks[k - 1] if r else None
            note = f"｜⑥：{check}" + (PAYWALL_NOTE if check == "全文無法取得" else "") if check else ""
            lines.append(f"  - 原本的證據 {k}：{e.claim}｜{e.url}｜「{e.quote}」{note}")
        lines += source_lines(it.snippets, r.item.passages if r else {})   # 摘要已由 check._items 去重
        lines.append(f"  - 查核員的說明：{r.verdict.explanation}" if r and r.verdict
                     else "  - 原本沒有任何證據（沒有附網址或引句）")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n\n逐項修正理由與證據（規則見操作手冊）；技術名稱與用途不能改。"


def apply_repair(original: ProposedTech, fix: RepairedItem) -> ProposedTech | None:
    """套用修正：只換理由與證據；放棄或沒有證據時回傳 None。"""
    if fix.gave_up or not fix.evidence:
        return None
    return original.model_copy(update={"reason": fix.reason, "evidence": list(fix.evidence)})


async def repair(w: WasteInput, items: list[CheckItem], results: dict[int, RoundResult | None], stats: RunStats,
                 trace: CodeTrace, search: SearchFn) -> dict[int, ProposedTech]:
    """一次呼叫修正同一題所有要修的項目（results＝⑥ 第一輪的結果，None＝原本沒有證據）；
    回傳 {項目編號: 修正後的項目}（放棄的不在裡面）。"""
    deps = M3Deps(role=ROLE, budget=SearchBudget({ROLE: settings.M6_REPAIR_SEARCHES}), log=trace.log, search=search,
                  allowed_ids={str(it.idx) for it in items})
    r = await run_role(repair_agent, build_repair_prompt(w, items, results), deps, stats, role=ROLE,
                       failures=trace.failures)
    if missing := _missing(deps, r.output):
        trace.failures.append({"round": None, "role": ROLE, "attempt": "漏答", "error": f"重試用完仍漏答項目 {missing}"})
    by_idx = {it.idx: it.tech for it in items}
    out = {}
    for fix in r.output.items:
        if fix.item in by_idx and (fixed := apply_repair(by_idx[fix.item], fix)) is not None:
            out[fix.item] = fixed
    return out
