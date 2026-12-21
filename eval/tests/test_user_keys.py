"""core/user_keys.py 與使用金鑰的地方：使用者自帶金鑰（每次請求帶來、只放在這次請求期間）。
不呼叫 LLM、不連網。"""
import asyncio
import os
import unittest
from unittest.mock import patch

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from core import embeddings, user_keys
from core.config import settings
from core.llm import CircuitOpenError, _CircuitBreakerModel, provider_model
from modules.m6_grounding import fulltext
from tools import web_search

A = user_keys.UserKeys(openrouter="sk-or-v1-AAAA", tavily="tvly-AAAA")
B = user_keys.UserKeys(openrouter="sk-or-v1-BBBB", tavily="tvly-BBBB")


class UserKeysTests(unittest.TestCase):
    def test_repr_hides_keys(self):
        # 金鑰不能因為被印出來（log、例外訊息）而外流
        self.assertNotIn("AAAA", repr(A))
        self.assertNotIn("AAAA", str(A))

    def test_use_sets_and_restores(self):
        with patch.object(settings, "REQUIRE_USER_KEYS", True):
            with user_keys.use(A):
                self.assertEqual(user_keys.openrouter_key(), "sk-or-v1-AAAA")
                self.assertEqual(user_keys.tavily_key(), "tvly-AAAA")
            with self.assertRaises(user_keys.MissingKeyError):
                user_keys.openrouter_key()

    def test_required_mode_ignores_env(self):
        # 主機上即使環境變數有金鑰，也不能拿來替沒帶金鑰的請求付錢
        env = {"OPENROUTER_API_KEY": "sk-or-v1-SERVER", "TAVILY_API_KEY": "tvly-SERVER"}
        with patch.object(settings, "REQUIRE_USER_KEYS", True), patch.dict(os.environ, env):
            with self.assertRaises(user_keys.MissingKeyError):
                user_keys.openrouter_key()
            with self.assertRaises(user_keys.MissingKeyError):
                user_keys.tavily_key()
            with user_keys.use(user_keys.UserKeys(openrouter="sk-or-v1-AAAA", tavily=None)), \
                    self.assertRaises(user_keys.MissingKeyError):
                user_keys.tavily_key()

    def test_local_dev_uses_env(self):
        env = {"OPENROUTER_API_KEY": "sk-or-v1-LOCAL", "TAVILY_API_KEY": "tvly-LOCAL"}
        with patch.object(settings, "REQUIRE_USER_KEYS", False), patch.dict(os.environ, env):
            self.assertEqual(user_keys.openrouter_key(), "sk-or-v1-LOCAL")
            self.assertEqual(user_keys.tavily_key(), "tvly-LOCAL")
            # 有帶就用帶來的
            with user_keys.use(A):
                self.assertEqual(user_keys.openrouter_key(), "sk-or-v1-AAAA")

    def test_keys_isolated_between_concurrent_runs(self):
        # 兩個請求同時跑：各自的 OpenRouter 連線用各自的金鑰，不會混用
        model = provider_model("openrouter:openai/gpt-test")
        seen: dict[str, list[str]] = {"A": [], "B": []}

        async def run(name, keys):
            with user_keys.use(keys):
                for _ in range(3):
                    seen[name].append(model.client.api_key)
                    await asyncio.sleep(0)

        async def main():
            await asyncio.gather(run("A", A), run("B", B))

        with patch.object(settings, "REQUIRE_USER_KEYS", True):
            asyncio.run(main())
        self.assertEqual(seen, {"A": ["sk-or-v1-AAAA"] * 3, "B": ["sk-or-v1-BBBB"] * 3})

    def test_same_key_reuses_client(self):
        model = provider_model("openrouter:openai/gpt-test")
        with patch.object(settings, "REQUIRE_USER_KEYS", True):
            with user_keys.use(A):
                first = model.client
                self.assertIs(model.client, first)
            with user_keys.use(B):
                self.assertIsNot(model.client, first)

    def test_embeddings_use_request_key(self):
        with patch.object(settings, "REQUIRE_USER_KEYS", True):
            with user_keys.use(A):
                self.assertEqual(embeddings._get_client().api_key, "sk-or-v1-AAAA")
            with user_keys.use(B):
                self.assertEqual(embeddings._get_client().api_key, "sk-or-v1-BBBB")


class _FakeTavily:
    """記下 Authorization 標頭，不連網。"""
    def __init__(self):
        self.auth = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None, headers=None):
        import httpx
        self.auth.append(headers["Authorization"])
        return httpx.Response(200, json={"results": []}, request=httpx.Request("POST", url))


class TavilyKeyTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_and_extract_use_request_key(self):
        client = _FakeTavily()
        with patch.object(settings, "REQUIRE_USER_KEYS", True), user_keys.use(A):
            await web_search.tavily_search("q", client=client)
            await fulltext.tavily_extract(["https://example.gov.tw/a"], client=client)
        self.assertEqual(client.auth, ["Bearer tvly-AAAA", "Bearer tvly-AAAA"])

    async def test_search_without_key_raises(self):
        with patch.object(settings, "REQUIRE_USER_KEYS", True):
            with self.assertRaises(RuntimeError):
                await web_search.tavily_search("q", client=_FakeTavily())


def _failing(status: int, calls: list):
    def fn(messages, info):
        calls.append(user_keys.openrouter_key())
        if user_keys.openrouter_key() == "sk-or-v1-AAAA":
            raise ModelHTTPError(status, "x/y")
        return ModelResponse(parts=[TextPart("ok")])
    return fn


class BreakerPerKeyTests(unittest.IsolatedAsyncioTestCase):
    async def _hammer(self, status: int):
        calls: list = []
        model = _CircuitBreakerModel(FunctionModel(_failing(status, calls)), failure_threshold=2, cooldown_seconds=60)
        agent = Agent(model)
        with patch.object(settings, "REQUIRE_USER_KEYS", True):
            for _ in range(3):
                with user_keys.use(A), self.assertRaises((ModelHTTPError, CircuitOpenError)):
                    await agent.run("hi")
            with user_keys.use(B):
                result = await agent.run("hi")
        return calls, result

    async def test_bad_key_does_not_open_breaker_for_others(self):
        # A 的金鑰錯誤（401）不算模型故障：A 自己每次都照樣呼叫，B 也不受影響
        calls, result = await self._hammer(401)
        self.assertEqual(result.output, "ok")
        self.assertEqual(calls.count("sk-or-v1-AAAA"), 3)

    async def test_failures_counted_per_key(self):
        # A 連續 500 達門檻後，只有 A 的斷路器開啟（第 3 次不再呼叫），B 照常呼叫
        calls, result = await self._hammer(500)
        self.assertEqual(result.output, "ok")
        self.assertEqual(calls.count("sk-or-v1-AAAA"), 2)
        self.assertEqual(calls.count("sk-or-v1-BBBB"), 1)


if __name__ == "__main__":
    unittest.main()


class DirectProviderTests(unittest.TestCase):
    def test_direct_providers_refused_when_user_keys_required(self):
        # 直連 Anthropic／OpenAI／Google 用的是主機環境變數的金鑰，雲端主機上不允許（只能經 OpenRouter 用使用者的金鑰）
        with patch.object(settings, "REQUIRE_USER_KEYS", True):
            for spec in ("anthropic:claude-test", "openai:gpt-test", "google:gemini-test"):
                with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, "REQUIRE_USER_KEYS"):
                    provider_model(spec)
            provider_model("openrouter:openai/gpt-test")   # OpenRouter 照常
