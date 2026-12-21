"""Unit tests for core/llm.role_model（每個角色一個模型，不換家）。不呼叫 LLM。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_llm_roles
"""
import os
import unittest
from unittest.mock import patch

from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel

from core.llm import _CircuitBreakerModel, provider_model, role_model

# 直連 Anthropic、OpenAI 時建立模型就要金鑰；.env 改經 OpenRouter 後不一定有，測試自帶假的
_DIRECT_KEYS = {"ANTHROPIC_API_KEY": "test-key", "OPENAI_API_KEY": "test-key"}


class RoleModelTests(unittest.TestCase):
    def test_providers(self):
        cases = {
            "anthropic:claude-opus-5-5": (AnthropicModel, None),
            "openai:gpt-test": (OpenAIResponsesModel, None),   # gpt-5.6 搭配工具必須走 Responses API
            "openrouter:meta-llama/llama-test": (OpenRouterModel, "https://openrouter.ai/api/v1"),
            "openrouter:anthropic/claude-test": (OpenRouterModel, "https://openrouter.ai/api/v1"),
        }
        for spec, (cls, base_url) in cases.items():
            with self.subTest(spec=spec), patch.dict(os.environ, _DIRECT_KEYS):
                model = role_model(spec)
                self.assertIsInstance(model, _CircuitBreakerModel)       # 有斷路器、沒有備援
                self.assertIsInstance(model.wrapped, cls)
                self.assertEqual(model.model_name, spec.split(":", 1)[1])
                if base_url:
                    self.assertEqual(model.base_url.rstrip("/"), base_url)

    def test_circuit_breaker_forwards_model_interface(self):
        # 斷路器只加斷路邏輯，其餘介面與被包的模型相同；各自計數，所以依物件本身比較、可以當 dict 鍵
        model = role_model("openrouter:anthropic/claude-test")
        inner = model.wrapped
        for name in ("model_name", "system", "label", "model_id", "base_url", "profile", "settings", "provider"):
            with self.subTest(name=name):
                self.assertEqual(getattr(model, name), getattr(inner, name))
        other = role_model("openrouter:anthropic/claude-test")
        self.assertNotEqual(model, other)
        self.assertEqual(len({model, other}), 2)

    def test_openrouter_skips_json_mode(self):
        # 不是每個上游都接受「JSON 模式＋工具」同時出現；輸出由工具輸出或 PromptedOutput 的提示詞要求 JSON
        model = role_model("openrouter:meta-llama/llama-test")
        self.assertFalse(model.wrapped.profile.get("supports_json_object_output", False))

    def test_token_usage_extracted_from_openai_compatible_response(self):
        # pydantic-ai 2.10.0 搭配 genai-prices 0.1.x 時，多出的 output_reasoning_tokens 欄位讓用量解析失敗、
        # token 數變成 0（requirements.txt 釘 genai-prices==0.0.73）。以 OpenRouter 實際回傳的格式檢查
        from pydantic_ai.usage import RequestUsage
        data = {"model": "meta-llama/llama-4-maverick", "usage": {
            "prompt_tokens": 22, "completion_tokens": 3, "total_tokens": 25,
            "completion_tokens_details": {"reasoning_tokens": 0}}}
        u = RequestUsage.extract(data, provider="openai", provider_url="https://openrouter.ai/api/v1/",
                                 provider_fallback="openai", api_flavor="chat")
        self.assertEqual((u.input_tokens, u.output_tokens), (22, 3))

    def test_default_role_models(self):
        # 換模型降成本（使用者 2026-10-15 決定；計畫 2026-10-15-m3-model-cost.md〔已刪除，見 git 歷史〕）：
        # 四個辯論角色盡量來自不同的廠商（目前 Anthropic、OpenAI、Google 三家）。
        # 路徑（2026-11-11；計畫 2026-11-11-llm-via-openrouter.md〔已刪除，見 git 歷史〕）：所有角色都經 OpenRouter
        from modules.m3_tech_feasibility.config import settings
        from modules.m6_grounding.config import settings as m6_settings
        router = "https://openrouter.ai/api/v1"
        expected = {
            "M3_MODEL_MANAGER": ("openrouter:anthropic/claude-sonnet-5.5", OpenRouterModel, router),
            "M3_MODEL_TECH": ("openrouter:openai/gpt-6.1-sol", OpenRouterModel, router),
            "M3_MODEL_CONSULTANT": ("openrouter:google/gemini-3.8-flash", OpenRouterModel, router),
            "M3_MODEL_WASTE": ("openrouter:anthropic/claude-haiku-5.5", OpenRouterModel, router),
        }
        for name, (spec, cls, base_url) in expected.items():
            with self.subTest(name=name):
                self.assertEqual(getattr(settings, name), spec)
                model = role_model(spec)
                self.assertIsInstance(model.wrapped, cls)
                if base_url:
                    self.assertEqual(model.base_url.rstrip("/"), base_url)
        # ⑥：修正 agent（Claude）與判斷者（Gemini）都經 OpenRouter
        self.assertEqual(m6_settings.M6_REPAIR_MODEL, "openrouter:anthropic/claude-sonnet-5.5")
        self.assertEqual(m6_settings.M6_JUDGE_MODEL, "openrouter:google/gemini-3.1-pro-preview")

    def test_every_default_goes_through_openrouter(self):
        # 所有 LLM 與 embedding 都經 OpenRouter：預設設定不能再出現直連 Anthropic、OpenAI、Google 的寫法
        import os
        from unittest.mock import patch
        from core import embeddings, llm
        from core.config import settings as core_settings
        from modules.m3_tech_feasibility.agents import ROLE_MODELS
        from modules.m6_grounding.config import settings as m6_settings
        specs = [*ROLE_MODELS.values(), m6_settings.M6_REPAIR_MODEL, m6_settings.M6_JUDGE_MODEL]
        for spec in specs:
            with self.subTest(spec=spec):
                self.assertTrue(spec.startswith("openrouter:"), spec)
        # 模組 1 的備援：GPT、Gemini、Claude 都經 OpenRouter
        self.assertIsInstance(llm._openai_model.wrapped, OpenRouterModel)
        self.assertIsInstance(llm._claude_model.wrapped, OpenRouterModel)
        self.assertIsInstance(llm._gemini_model.wrapped, OpenRouterModel)
        self.assertEqual(core_settings.EMBEDDING_MODEL, "openai/text-embedding-3-small")
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
            self.assertEqual(str(embeddings._get_client().base_url).rstrip("/"), llm.OPENROUTER_BASE_URL)

    def test_embeddings_does_not_import_llm(self):
        # 只需要 embedding 的腳本不必載入各家 LLM 的套件：網址常數放在 core/config.py
        from pathlib import Path
        from core import config, embeddings, llm
        self.assertNotIn("core.llm", Path(embeddings.__file__).read_text(encoding="utf-8"))
        self.assertEqual(llm.OPENROUTER_BASE_URL, config.OPENROUTER_BASE_URL)

    def test_provider_model_has_no_circuit_breaker(self):
        # provider_model 只建模型、不包斷路器（斷路器由 role_model 加上）；直連 Google 需要金鑰，不在單元測試建
        model = provider_model("openrouter:openai/gpt-test")
        self.assertIsInstance(model, OpenRouterModel)
        self.assertNotIsInstance(model, _CircuitBreakerModel)

    def test_default_thinking(self):
        # consultant、waste 用模型預設
        from modules.m3_tech_feasibility.config import settings
        self.assertEqual(settings.M3_THINKING, {"manager": "high", "tech": "medium",
                                                "consultant": "", "waste": ""})

    def test_bad_spec_rejected(self):
        # OpenRouter 的代號沒有「廠商/」時直接報錯，訊息說明正確的寫法
        with self.assertRaisesRegex(ValueError, "廠商/模型"):
            role_model("openrouter:gpt-test")
        for spec in ("claude-opus-5-5", "unknown:model", "openai:"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                role_model(spec)


if __name__ == "__main__":
    unittest.main()
