"""route agent：依使用者的第一句話判斷情境（1／2／3），決定這一班車停哪些站。

只決定「從哪種情境上車」，之後的站序由 route_rules.py 與 graph.py 固定，LLM 不決定下一站。
判斷失敗時走情境 1：情境 1 停所有站，不會因判斷錯誤而漏掉檢查。
"""
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from core.config import settings
from core.llm import fallback_model, run_with_budget


class RouteDecision(BaseModel):
    scenario: Literal[1, 2, 3] = Field(description="1＝不知道怎麼辦（完整流程）；2＝找再利用技術；3＝確認技術的法規風險")
    reason: str = Field(min_length=1, description="判斷依據（一句繁體中文，顯示給使用者）")


route_agent = Agent(
    fallback_model,
    name="route_agent",
    output_type=RouteDecision,
    system_prompt=(Path(__file__).parent / "sop" / "route.md").read_text(encoding="utf-8"),
)

FALLBACK = RouteDecision(scenario=1, reason="無法判斷情境，改走完整流程")


async def decide_scenario(question: str) -> RouteDecision:
    try:
        result = await run_with_budget(
            route_agent, f"使用者的第一句話：{question}",
            per_attempt_timeout=settings.LLM_TIMEOUT_INTERACTIVE_SEC,
            total_timeout=settings.LLM_TIMEOUT_INTERACTIVE_TOTAL_SEC,
        )
        return result.output
    except Exception:
        logging.warning("route agent failed; falling back to scenario 1", exc_info=True)
        return FALLBACK
