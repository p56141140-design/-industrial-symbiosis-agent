"""文字轉向量（embedding）：模組 ⑥ 從網頁全文挑出最相關的段落時使用。

比喻：把一句話換成一串數字座標，意思越接近的句子，座標越靠近；⑥ 依座標距離挑出和說法最相近的段落。

- 模型：settings.EMBEDDING_MODEL（預設 OpenAI text-embedding-3-small），經 OpenRouter 呼叫（OpenAI 相容介面，沿用 openai 套件）
- 金鑰：這次請求帶來的使用者金鑰，本機開發時用 .env 的 OPENROUTER_API_KEY（core/user_keys.py）；
  每把金鑰第一次呼叫時才建立連線，單元測試不呼叫就不需要金鑰
"""
from collections import OrderedDict

from openai import AsyncOpenAI

from core import user_keys
from core.config import OPENROUTER_BASE_URL, settings


# 金鑰代號 → 連線；最多保留 settings.USER_KEY_CACHE_SIZE 把
_clients: OrderedDict[str, AsyncOpenAI] = OrderedDict()


def _get_client() -> AsyncOpenAI:
    key = user_keys.openrouter_key()
    if not key:
        raise RuntimeError("請在 .env 設定 OPENROUTER_API_KEY（embedding 經 OpenRouter 呼叫）")
    kid = user_keys.key_id(key)
    client = _clients.get(kid)
    if client is None:
        client = _clients[kid] = AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=key)
        while len(_clients) > settings.USER_KEY_CACHE_SIZE:
            _clients.popitem(last=False)
    _clients.move_to_end(kid)
    return client


async def embed(texts: list[str]) -> list[list[float]]:
    """一次把多段文字轉成向量（一次 API 呼叫），回傳順序與輸入相同。"""
    if not texts:
        return []
    resp = await _get_client().embeddings.create(model=settings.EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in sorted(resp.data, key=lambda d: d.index)]


def to_pgvector(vector: list[float]) -> str:
    """轉成 pgvector 的文字格式，例如 '[0.1,0.2]'。"""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"
