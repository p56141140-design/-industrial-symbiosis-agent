"""模組 3 的 agent。每個角色指定一個模型（core/llm.role_model），失敗時同一個模型重試，不換家。

- waste_agent、tech_agent、consultant_agent、manager_agent：辯論的四個角色（流程見 debate.py）
輸出格式依廠商選擇（structured()）：Claude 用 PromptedOutput（提示詞要求 JSON，Claude Opus 5.5 不接受強制工具呼叫）；
其他廠商用工具輸出（gpt-oss 在 PromptedOutput 下會去呼叫不存在的 json 工具，Groq 直接拒絕）。
"""
import asyncio
import logging
import time

from pydantic_ai import Agent, ModelRetry, PromptedOutput, RunContext
from pydantic_ai.profiles.anthropic import anthropic_model_profile, resolve_anthropic_effort

from core.llm import role_model
from modules.m3_tech_feasibility.config import settings
from modules.m3_tech_feasibility.prompts import system_prompt
from modules.m3_tech_feasibility.schemas import (
    M3Deps, ManagerDecision, RunStats,
)
from modules.m6_grounding.quotes import fix_request, quote_problems, strip_unsupported
from tools.web_search import search_for_agent


def is_claude(spec: str) -> bool:
    """這個模型設定（「廠商:模型」）是不是 Claude：直連 Anthropic，或經 OpenRouter 的 anthropic/…。"""
    return spec.startswith(("anthropic:", "openrouter:anthropic/"))


def structured(spec: str, schema):
    """這個模型（「廠商:模型」）的結構化輸出方式：Claude（直連或經 OpenRouter）用 PromptedOutput，其他用工具輸出。"""
    return PromptedOutput(schema) if is_claude(spec) else schema


# 角色 -> 模型設定（「廠商:模型」）
ROLE_MODELS: dict[str, str] = {
    "manager": settings.M3_MODEL_MANAGER, "tech": settings.M3_MODEL_TECH,
    "consultant": settings.M3_MODEL_CONSULTANT, "waste": settings.M3_MODEL_WASTE,
}


def output_for(role: str, schema):
    """某個角色的結構化輸出方式（見 structured()）。"""
    return structured(ROLE_MODELS[role], schema)


def add_search_tool(agent: Agent) -> Agent:
    """幫 agent 加上網路搜尋工具；次數、紀錄與搜尋函式都從 deps 拿（M3Deps）。"""
    @agent.tool
    async def web_search(ctx: RunContext[M3Deps], query: str) -> str:
        """上網查資料（只會回傳政府、期刊、學術平台、臺灣法人／基金會網站的結果）。query：要查的關鍵字，例如成分或物化性質。"""
        d = ctx.deps
        return await search_for_agent(d.role, query, d.budget, d.log, search=d.search)
    return agent


# 辯論的四個角色（docs/建置紀錄/模組3建置.md F4 的 4C）：
# waste_agent、tech_agent、consultant 可以上網查（次數由 M3Deps.budget 依角色分配）；manager 沒有搜尋工具。
# waste、tech、consultant 每一輪的輸出格式不同，由 run_role(output_type=...) 指定。
waste_agent = add_search_tool(Agent(role_model(settings.M3_MODEL_WASTE), deps_type=M3Deps))


@waste_agent.system_prompt
def _waste_system_prompt(ctx: RunContext[M3Deps]) -> str:
    # 搜尋次數依這次執行拿到的額度寫：第一次辯論 2 次；⑥ 退回時只核對事實、額度 0 次，提示詞不能還寫 2 次
    return system_prompt("waste_agent.md", role="waste", searches=ctx.deps.budget.quota("waste"))


tech_agent = add_search_tool(Agent(role_model(settings.M3_MODEL_TECH), deps_type=M3Deps,
                                   system_prompt=system_prompt("tech_agent.md", role="tech")))
consultant_agent = add_search_tool(Agent(role_model(settings.M3_MODEL_CONSULTANT), deps_type=M3Deps,
                                         system_prompt=system_prompt("consultant.md", role="consultant")))
manager_agent = Agent(role_model(settings.M3_MODEL_MANAGER), deps_type=M3Deps,
                      output_type=output_for("manager", ManagerDecision), system_prompt=system_prompt("manager.md"),
                      retries=2)


@manager_agent.output_validator
def _only_from_proposals(ctx: RunContext[M3Deps], out: ManagerDecision) -> ManagerDecision:
    """4C 的 Command：manager 只能從組員的提案中挑選；選了不存在的編號就要求重選。"""
    unknown = [pid for pid in out.selected if pid not in ctx.deps.allowed_ids]
    if unknown:
        raise ModelRetry(f"只能從提案清單中挑選；這些編號不存在：{unknown}。可選的編號：{sorted(ctx.deps.allowed_ids)}")
    out.selected = list(dict.fromkeys(out.selected))
    return out


def run_total_sec(role: str) -> float:
    """這個角色每次執行的總時間上限。"""
    return settings.M3_RUN_TOTAL_SEC_BY_ROLE.get(role, settings.M3_RUN_TOTAL_SEC)


THINKING_LEVELS = {"minimal", "low", "medium", "high", "xhigh"}


def thinking_for(role: str) -> str | None:
    """這個角色的思考強度；空字串回傳 None（不設定，用模型預設），不合法的值直接報錯。"""
    level = settings.M3_THINKING.get(role, "")
    if not level:
        return None
    if level not in THINKING_LEVELS:
        raise ValueError(f"M3_THINKING_{role.upper()} 必須是 {sorted(THINKING_LEVELS)} 之一或空字串：{level!r}")
    return level


def _profile_knows_adaptive(spec: str) -> bool:
    """pydantic-ai 的名單上有沒有這個 Claude 模型（有才會把統一設定翻成 adaptive＋effort）。"""
    profile = anthropic_model_profile(spec.split(":", 1)[1]) or {}
    return bool(profile.get("anthropic_supports_adaptive_thinking", False))


def thinking_settings(role: str) -> dict:
    """這個角色送給模型的思考設定。pydantic-ai 不認得的 Claude 模型（例如 Opus 5.5）會被翻成
    budget_tokens 而被拒絕（400），改為直接指定 adaptive 與 effort；名單納入後自動改回統一設定。"""
    level = thinking_for(role)
    if level is None:
        return {}
    spec = ROLE_MODELS[role]
    if spec.startswith("anthropic:") and not _profile_knows_adaptive(spec):
        return {"anthropic_thinking": {"type": "adaptive"},
                "anthropic_effort": resolve_anthropic_effort(level, supports_xhigh=True)}
    return {"thinking": level}


async def _wait(sec: float) -> None:
    """重試前的等待（單元測試換成不等待的版本）。"""
    await asyncio.sleep(sec)


MAX_ERROR_CHARS = 2000


def _describe(exc: BaseException) -> str:
    """失敗紀錄的錯誤訊息：類型＋訊息，再接上引發它的錯誤（pydantic-ai 把欄位驗證的細節掛在 __cause__），
    最多 MAX_ERROR_CHARS 字。"""
    parts, seen, e = [], set(), exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        retry = getattr(e, "tool_retry", None)          # ToolRetryError：退回給模型的驗證錯誤內容
        detail = retry.model_response() if retry is not None else str(e)
        parts.append(f"{type(e).__name__}: {detail}")
        e = e.__cause__
    return " ← ".join(parts)[:MAX_ERROR_CHARS]


def _release_failed_searches(deps, start: int, used_before: int) -> None:
    """把這次失敗的執行中、這個角色的搜尋標為 failed_attempt，並歸還這次用掉的次數。
    歸還依額度的使用次數計算（不是紀錄筆數）：逾時剛好停在搜尋途中時，那次扣了額度卻沒有紀錄（審查 Minor 4）。"""
    for r in deps.log.records[start:]:
        if r.role == deps.role:
            r.failed_attempt = True
    deps.budget.refund(deps.role, deps.budget.used(deps.role) - used_before)


async def run_role(agent: Agent, prompt: str, deps, stats: RunStats, *, role: str, output_type=None,
                   failures: list | None = None, round_no: int | None = None):
    """執行一個角色：同一個模型最多試 M3_LLM_ATTEMPTS 次，第 2 次起先等 M3_RETRY_WAIT_SEC 秒
    （等斷路器冷卻、等短暫斷線恢復）；仍失敗就丟出最後一次的錯誤（不換家）。
    failures：每次失敗加一筆 {round, role, attempt, error}（退件單；重試後成功的失敗也記）。
    失敗那次執行的搜尋標 failed_attempt，次數還給這個角色（重試是新的對話，看不到前一次的結果）。"""
    last_exc: Exception | None = None
    model_settings = {"timeout": settings.M3_REQUEST_TIMEOUT_SEC, "max_tokens": settings.M3_MAX_OUTPUT_TOKENS}
    model_settings.update(thinking_settings(role))
    for attempt in range(1, settings.M3_LLM_ATTEMPTS + 1):
        if attempt > 1:
            await _wait(settings.M3_RETRY_WAIT_SEC)
        started = time.monotonic()
        start, used_before = len(deps.log.records), deps.budget.used(role)
        try:
            result = await asyncio.wait_for(
                agent.run(prompt, deps=deps, output_type=output_type, model_settings=model_settings),
                timeout=run_total_sec(role),
            )
        except Exception as exc:
            logging.warning("m3 %s attempt %d failed: %s", role, attempt, type(exc).__name__)
            if failures is not None:
                failures.append({"round": round_no, "role": role, "attempt": attempt, "error": _describe(exc)})
            last_exc = exc
            _release_failed_searches(deps, start, used_before)
            continue
        stats.add(result.usage, result.response.model_name, time.monotonic() - started, role)
        return await _check_quotes(agent, result, deps, stats, role, output_type, model_settings, failures, round_no)
    raise last_exc


# 有引句修正輪的角色：會搜尋、自己寫證據的角色。manager 重交整份輸出可能改掉決定，只拿掉錯的引句
FIX_TURN_ROLES = {"tech", "consultant", "repair"}


async def _check_quotes(agent: Agent, result, deps, stats: RunStats, role: str, output_type, model_settings,
                        failures: list | None = None, round_no: int | None = None):
    """程式當場檢查引句（子專案 2 的預防做法 4）：引句不在該網址的搜尋摘要裡，就在同一段對話請它改一次；
    仍有錯（或這一次呼叫失敗）就拿掉錯的引句，不讓整題失敗。網址不是這一題搜尋到的證據直接拿掉。
    修正輪失敗時和外層重試一樣記進 failures（attempt 標「引句修正輪」）、這一輪的搜尋標 failed_attempt 並歸還（審查 Minor 3）。"""
    if role in FIX_TURN_ROLES and quote_problems(result.output, deps.log):
        started = time.monotonic()
        start, used_before = len(deps.log.records), deps.budget.used(role)
        try:
            fixed = await asyncio.wait_for(
                agent.run(fix_request(quote_problems(result.output, deps.log)), deps=deps, output_type=output_type,
                          model_settings=model_settings, message_history=result.all_messages()),
                timeout=run_total_sec(role),
            )
            stats.add(fixed.usage, fixed.response.model_name, time.monotonic() - started, role)
            result = fixed
        except Exception as exc:
            logging.warning("m3 %s quote fix failed: %s", role, type(exc).__name__)
            if failures is not None:
                failures.append({"round": round_no, "role": role, "attempt": "引句修正輪", "error": _describe(exc)})
            _release_failed_searches(deps, start, used_before)
    strip_unsupported(result.output, deps.log)
    return result

