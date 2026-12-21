"""LLM 的共用零件。

可靠性的四層設計：
  第 1 層（逾時）      -> run_with_budget()
  第 2 層（備援）      -> FallbackModel(fallback_on=(Exception,))
  第 3 層（斷路器）    -> _CircuitBreakerModel
  第 4 層（降級回覆）  -> 由呼叫端負責（例如 route agent 改走情境 1、模組 1 改回固定問句）
"""
import asyncio
import time
from collections import OrderedDict
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from openai import AsyncOpenAI
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model, StreamedResponse, create_async_http_client
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from core import user_keys
from core.config import OPENROUTER_BASE_URL, settings


# 斷路器
class CircuitOpenError(Exception): #Exception 是官方標準的錯誤回報單範本，使用Exception這個class為基礎來建立
    """
    斷路器開啟期間不呼叫被包裝的 LLM，直接丟出這個例外。 
    """
    def __init__(self, provider: str): 
        super().__init__(f"circuit open for LLM '{provider}' (cooling down)") #super()：代表呼叫它的「父類別」
        self.provider = provider 

# 金鑰本身的問題（401／403 金鑰錯誤或被收回、402 額度用完）是那位使用者的事，不是模型故障，不計入斷路器
_KEY_PROBLEM_STATUS = {401, 402, 403}


def _breaker_key() -> str:
    """斷路器依使用者的金鑰分開計數：A 的金鑰一直失敗，不能讓 B 也被擋下。"""
    try:
        return user_keys.key_id(user_keys.openrouter_key())
    except user_keys.MissingKeyError:
        return "-"


class _CircuitBreakerModel(WrapperModel):
    """包在模型外面的斷路器。其餘介面（模型名稱、設定、token 計算等）由 pydantic-ai 的 WrapperModel 原樣轉給被包的模型。
    計數依金鑰分開（_breaker_key），最多保留 settings.USER_KEY_CACHE_SIZE 把金鑰的計數。"""

    # WrapperModel 是 dataclass：預設「包同一個模型就算相等」且不能當 dict 鍵；斷路器各自計數，維持依物件本身比較
    __eq__, __hash__ = object.__eq__, object.__hash__

    def __init__(self, wrapped: Model, *, failure_threshold: int, cooldown_seconds: float):
        super().__init__(wrapped)             # self.wrapped＝被包裝起來的 LLM
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        # 金鑰代號 → [連續失敗次數, 斷路器開啟的時間（None＝關閉）]
        self._state: OrderedDict[str, list] = OrderedDict()

    @property
    def base_url(self) -> str | None:
        # Model 預設回傳 None，WrapperModel 沒有轉發這一項
        return self.wrapped.base_url

    # 定義LLM是處於什麼狀態
    def _slot(self) -> list:
        key = _breaker_key()
        slot = self._state.get(key)
        if slot is None:
            slot = self._state[key] = [0, None]
            while len(self._state) > settings.USER_KEY_CACHE_SIZE:
                self._state.popitem(last=False)
        self._state.move_to_end(key)
        return slot

    def _is_open(self) -> bool: #判斷斷路器目前是開啟還是關閉；冷卻時間過了就自動關閉
        slot = self._slot()
        if slot[1] is None:
            return False
        if time.monotonic() - slot[1] >= self._cooldown_seconds:
            slot[1] = None
            return False
        return True

    def _on_success(self) -> None: #成功：失敗次數歸零，斷路器開著的話就關閉
        slot = self._slot()
        slot[0], slot[1] = 0, None

    def _on_failure(self, exc: Exception) -> None: #失敗：失敗次數加一，達到門檻就開啟斷路器
        if getattr(exc, "status_code", None) in _KEY_PROBLEM_STATUS or isinstance(exc, user_keys.MissingKeyError):
            return
        slot = self._slot()
        slot[0] += 1
        if slot[0] >= self._failure_threshold and slot[1] is None:
            slot[1] = time.monotonic()

    # 在把 Prompt 真正發送給 LLM 前，先確認它目前是否可以正常運作
    async def request(self, *args, **kwargs) -> ModelResponse:
        if self._is_open():
            raise CircuitOpenError(self.wrapped.system) #raise是丟出去一個錯誤狀態
        try:
            response = await self.wrapped.request(*args, **kwargs) #await是用於暫停執行目前的運行，直到被調用的非同步任務完成並回傳結果為止
        except Exception as exc:
            self._on_failure(exc)
            raise
        self._on_success()
        return response #return 是等待所有資料都準備好才一次性打包回傳

    #串流輸出（邊產生邊回傳）
    @asynccontextmanager
    async def request_stream(self, *args, **kwargs) -> AsyncGenerator[StreamedResponse]:
        if self._is_open():
            raise CircuitOpenError(self.wrapped.system)
        try:
            async with self.wrapped.request_stream(*args, **kwargs) as stream: #async with 是建立將llm的結果一直輸出的管道，但當程式碼跑到async with以外就會關閉
                yield stream #yield 是拿到一點資料，就先丟出一點資料
        except Exception as exc:
            self._on_failure(exc)
            raise
        else:
            self._on_success()

# -- 把各家廠商的模型包上斷路器 --
def _wrap(model: Model) -> _CircuitBreakerModel:
    return _CircuitBreakerModel(
        model,
        failure_threshold=settings.CIRCUIT_BREAKER_FAILURE_THRESHOLD,
        cooldown_seconds=settings.CIRCUIT_BREAKER_COOLDOWN_SEC,
    )


# -- OpenRouter：GPT、Gemini、Claude 都經它呼叫 --
# 比喻：OpenRouter 像代購平台，一把金鑰、一個帳戶就能叫各家的模型，不用各家分別儲值

_key_clients: OrderedDict[str, AsyncOpenAI] = OrderedDict()
_shared_http_client = None


def _client_for_key(key: str) -> AsyncOpenAI:
    """同一把金鑰共用一個 OpenRouter 連線（所有角色共用），最多保留 settings.USER_KEY_CACHE_SIZE 把。"""
    global _shared_http_client
    kid = user_keys.key_id(key)
    client = _key_clients.get(kid)
    if client is None:
        if _shared_http_client is None:
            _shared_http_client = create_async_http_client()
        client = _key_clients[kid] = AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=key,
                                                 http_client=_shared_http_client)
        while len(_key_clients) > settings.USER_KEY_CACHE_SIZE:
            _key_clients.popitem(last=False)
    _key_clients.move_to_end(kid)
    return client


class _UserKeyOpenRouterProvider(OpenRouterProvider):
    """每次呼叫時才依這次請求的金鑰（core/user_keys.py）取連線：模型與 agent 在 import 時就建好、所有使用者共用，
    金鑰卻是每個使用者各自帶來的。pydantic-ai 的模型每次呼叫都透過 provider.client 取連線，所以在這裡換。"""

    def __init__(self):
        super().__init__(api_key="not-set")

    @property
    def client(self) -> AsyncOpenAI:
        # 本機開發沒有金鑰時放 not-set，真正呼叫才會被拒絕（401），import 與單元測試不報錯
        return _client_for_key(user_keys.openrouter_key() or "not-set")


def _openrouter(name: str) -> Model:
    """OpenRouter 上的模型（name 是 OpenRouter 的代號，例如 anthropic/claude-sonnet-5.5）。
    用 pydantic-ai 的 OpenRouterModel，不用「OpenAI 相容介面換 base_url」：它會把統一的思考強度（thinking）
    轉成 OpenRouter 的 reasoning，並在工具往返時把思考內容帶回去（Claude 開思考時必須帶回）。
    金鑰在每次呼叫時才取（_UserKeyOpenRouterProvider）：使用者帶來的，或本機開發時 .env 的 OPENROUTER_API_KEY。
    關掉 JSON 模式（response_format=json_object）：不是每個上游都接受 JSON 模式與工具同時出現，
    輸出由工具輸出或 PromptedOutput 的提示詞要求 JSON。"""
    if "/" not in name:
        # 不檢查的話，pydantic-ai 會丟出看不懂的「not enough values to unpack」（例如 .env 留著直連時的寫法 gpt-…）
        raise ValueError(f"OpenRouter 的模型代號要寫成「廠商/模型」（例如 openai/gpt-6.1-sol）：{name!r}")
    provider = _UserKeyOpenRouterProvider()
    profile = {**(provider.model_profile(name) or {}), "supports_json_object_output": False}
    return OpenRouterModel(name, provider=provider, profile=profile)


_openai_model = _wrap(_openrouter(settings.OPENAI_MODEL))
_gemini_model = _wrap(_openrouter(settings.GEMINI_MODEL))
_claude_model = _wrap(_openrouter(settings.ANTHROPIC_MODEL))


fallback_model = FallbackModel(
      _openai_model,_gemini_model,_claude_model,
    fallback_on=(Exception,),
)


# -- 每個角色指定一個模型（模組 ③；docs/建置紀錄/模組3建置.md F2，D3-2-1）--
def provider_model(spec: str) -> Model:
    """「廠商:模型」→ 那一家的模型（不包斷路器；系統的角色用 role_model 加上斷路器）。
    廠商：openrouter（所有模型的預設路徑）；直連的寫法保留：google、anthropic、openai。
    金鑰從 .env 讀取（OPENROUTER_API_KEY；直連另需 GEMINI_API_KEY 或 GOOGLE_API_KEY、ANTHROPIC_API_KEY、
    OPENAI_API_KEY）。"""
    provider, sep, name = spec.partition(":")
    if not sep or not name:
        raise ValueError(f"模型設定必須是「廠商:模型」：{spec!r}")
    if provider != "openrouter" and settings.REQUIRE_USER_KEYS:
        # 直連各家用的是主機環境變數的金鑰；雲端主機上只能經 OpenRouter 用使用者帶來的金鑰（core/user_keys.py）
        raise ValueError(f"REQUIRE_USER_KEYS=true 時只能用 openrouter 的模型（使用者自帶金鑰）：{spec!r}")
    if provider == "anthropic":
        model: Model = AnthropicModel(name)
    elif provider == "openai":
        # OpenAI 官方走 Responses API：gpt-5.6 系列搭配工具時不支援 Chat Completions（試跑回 400）
        model = OpenAIResponsesModel(name)
    elif provider == "google":
        model = GoogleModel(name)
    elif provider == "openrouter":
        model = _openrouter(name)
    else:
        raise ValueError(f"不支援的廠商 {provider!r}（anthropic、openai、google、openrouter）")
    return model


def role_model(spec: str) -> Model:
    """「廠商:模型」→ 單一廠商的模型（有斷路器、沒有備援）；廠商與金鑰見 provider_model()。

    比喻：fallback_model 像「這家店關了就換一家」；role_model 是「指定這位師傅，他今天不在就改天再來」，
    辯論每個角色用哪一家是實驗條件，不能自動換家。"""
    return _wrap(provider_model(spec))


## 在時間預算內執行 agent
# 一次回傳完整結果（不串流）
async def run_with_budget(
    agent: Agent,
    prompt: str,
    *, #接在星號後面的參數不能只傳數值，也必須明確寫出參數名稱
    per_attempt_timeout: float,
    total_timeout: float,):

    return await asyncio.wait_for(
        agent.run(prompt, model_settings={"timeout": per_attempt_timeout}),
        timeout=total_timeout,
    )
