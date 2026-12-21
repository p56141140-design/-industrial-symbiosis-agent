"""使用者自帶金鑰：每次請求由前端放在標頭帶來，只在這次請求期間放在 ContextVar，模型、embedding、
Tavily 要呼叫時才讀。

比喻：金鑰像客人自己帶來的會員卡，櫃台只在結帳那一刻刷一下就還給客人，不影印、不留在店裡。
所以金鑰不能放進工單（PostgreSQL 存檔）、result.json、trace.json 或 log；ContextVar 的值跟著這次請求
（含 LangGraph 為各站開的子任務），請求結束就不見，不同使用者同時使用也不會混到。

settings.REQUIRE_USER_KEYS＝true（雲端主機）時沒帶就拒絕，絕不退回主機環境變數的金鑰；
false（本機開發、eval）時沒帶就用 .env 的金鑰。"""
import hashlib
import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from core.config import settings


class MissingKeyError(RuntimeError):
    """需要使用者的金鑰，但這次請求沒有帶。"""


@dataclass(frozen=True)
class UserKeys:
    # repr=False：被印進 log 或例外訊息時不會露出金鑰
    openrouter: str | None = field(default=None, repr=False)
    tavily: str | None = field(default=None, repr=False)

    def __repr__(self) -> str:
        return f"UserKeys(openrouter={'set' if self.openrouter else 'none'}, tavily={'set' if self.tavily else 'none'})"

    __str__ = __repr__


_current: ContextVar[UserKeys | None] = ContextVar("user_keys", default=None)


@contextmanager
def use(keys: UserKeys):
    """這段期間（含其中開出的子任務）用 keys。"""
    token = _current.set(keys)
    try:
        yield keys
    finally:
        try:
            _current.reset(token)
        except ValueError:
            # 串流回應的產生器可能在不同的 Context 結束；那個 Context 本來就跟著請求一起消失
            _current.set(None)


def _get(name: str, env: str) -> str | None:
    keys = _current.get()
    value = getattr(keys, name) if keys else None
    if value:
        return value
    if settings.REQUIRE_USER_KEYS:
        raise MissingKeyError(f"這次請求沒有帶使用者的 {name} 金鑰")
    return os.getenv(env) or None


def openrouter_key() -> str | None:
    return _get("openrouter", "OPENROUTER_API_KEY")


def tavily_key() -> str | None:
    return _get("tavily", "TAVILY_API_KEY")


def key_id(key: str | None) -> str:
    """當快取或計數的鍵用：金鑰的 SHA-256 前 16 碼（記憶體裡也不拿金鑰本身當鍵）。"""
    return hashlib.sha256(key.encode()).hexdigest()[:16] if key else "-"
