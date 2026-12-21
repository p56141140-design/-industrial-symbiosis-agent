"""模組 1 的 agent：擷取（回答了哪些子項）與回覆（確認收到並問下一題）。

提示詞在 sop/；模型用共用的備援（core/llm.fallback_model：GPT → Gemini → Claude，都經 OpenRouter）。
"""
from pathlib import Path

from pydantic_ai import Agent

from core.llm import fallback_model
from modules.m1_requirement.schemas import AgentResult

_SOP = Path(__file__).parent / "sop"

extraction_agent = Agent(fallback_model, name="extraction_agent", output_type=AgentResult,
                         system_prompt=(_SOP / "extract.md").read_text(encoding="utf-8"))
reply_agent = Agent(fallback_model, name="reply_agent", output_type=str,
                    system_prompt=(_SOP / "reply.md").read_text(encoding="utf-8"))
