"""模組 4 的法規 agent：四個查閱工具共用每項 M4_TOOL_LIMIT 次；讀過的原文記在 deps.read，引用只收這些。
工具寫成 async：在事件迴圈裡依序執行，不進執行緒，計次不會因平行呼叫而多算。"""
from pathlib import Path

from pydantic_ai import Agent, ModelRetry, RunContext

from core.llm import fallback_model
from modules.m4_regulation.config import settings
from modules.m4_regulation.schemas import M4Deps, MergedQuestions, RegulationAssessment, visible_len

LIMIT_MSG = "已達查閱上限，請依已讀內容作答"

regulation_agent = Agent(
    fallback_model,
    name="regulation_agent",
    deps_type=M4Deps,
    output_type=RegulationAssessment,
    system_prompt=(Path(__file__).parent / "sop" / "regulation.md").read_text(encoding="utf-8"),
    retries=settings.M4_LENGTH_RETRIES,
)


@regulation_agent.output_validator
def _within_length(ctx: RunContext[M4Deps], out: RegulationAssessment) -> RegulationAssessment:
    """超過字數退回重寫；最後一次照收（不讓整項因為太長變成「法規檢查失敗」）。"""
    if (problems := out.too_long()) and ctx.retry < ctx.max_retries:
        raise ModelRetry("以下欄位太長，請縮短（只放法條的括號不算字數，括號裡放其他說明照算；先寫缺什麼資料或前提，再寫原因）：" + "；".join(problems))
    return out

# 把各項的待確認問題合併成最多 M4_MAX_QUESTIONS 題（不查法規、沒有工具）
question_agent = Agent(
    fallback_model,
    name="m4_question_agent",
    output_type=MergedQuestions,
    system_prompt=(Path(__file__).parent / "sop" / "questions.md").read_text(encoding="utf-8"),
    retries=settings.M4_LENGTH_RETRIES,
)


@question_agent.output_validator
def _short_questions(ctx: RunContext[None], out: MergedQuestions) -> MergedQuestions:
    long = [i for i, q in enumerate(out.questions, 1) if visible_len(q) > settings.M4_QUESTION_CHARS]
    if long and ctx.retry < ctx.max_retries:
        raise ModelRetry(f"第 {long} 題太長：每題只問一件事、{settings.M4_QUESTION_CHARS} 字內；"
                         "合併不了的問題寧可只留最重要的，不要塞成一句")
    return out


def _allowed(ctx: RunContext[M4Deps]) -> bool:
    ctx.deps.calls += 1
    return ctx.deps.calls <= settings.M4_TOOL_LIMIT


def _cut(text: str) -> str:
    n = settings.M4_PAGE_CHARS
    return text if len(text) <= n else f"{text[:n]}\n…（超過 {n} 字，以下省略）"


@regulation_agent.tool
async def read_index(ctx: RunContext[M4Deps]) -> str:
    """讀法規 wiki 的目錄（每頁一行摘要與標籤）；先讀這個再挑頁面。"""
    return ctx.deps.wiki.index() if _allowed(ctx) else LIMIT_MSG


@regulation_agent.tool
async def read_page(ctx: RunContext[M4Deps], name: str) -> str:
    """讀一個 wiki 頁面（法規、廢棄物、程序、概念、主管機關頁）；name＝頁名或 [[連結]]。"""
    if not _allowed(ctx):
        return LIMIT_MSG
    text = ctx.deps.wiki.page(name)
    return _cut(text) if text else f"找不到頁面「{name}」；請用目錄中的頁名，或用 grep_wiki 搜尋"


@regulation_agent.tool
async def grep_wiki(ctx: RunContext[M4Deps], keyword: str) -> str:
    """在 wiki 頁面中搜尋關鍵字（目錄找不到時用；可試同義詞，例如 爐石／爐碴）。"""
    if not _allowed(ctx):
        return LIMIT_MSG
    return "\n".join(ctx.deps.wiki.grep(keyword)) or f"沒有頁面包含「{keyword}」"


@regulation_agent.tool
async def read_raw(ctx: RunContext[M4Deps], ref: str) -> str:
    """讀法規原文的一段來核對；ref＝頁面中的原文連結，例如 共通性事業廢棄物再利用管理辦法_原文#第3條。"""
    if not _allowed(ctx):
        return LIMIT_MSG
    found = ctx.deps.wiki.raw(ref)
    if not found:
        return f"原文找不到「{ref}」；請用頁面中的原文連結（<法規>_原文#第N條 或 <法規>_<附表>_原文#編號…）"
    ref, text = found
    ctx.deps.read[ref] = text
    return f"[{ref}]\n{_cut(text)}"
