"""全文後備（子專案 2；docs/建置紀錄/模組6建置.md G3）：摘要找不到依據時，抓網頁全文、挑出最相關的幾段給 ⑥ 再判斷。

比喻：摘要像書背上的簡介，找不到就去圖書館借整本書（Tavily Extract），只翻和這句話最相關的幾頁（embedding 挑段落）。
- 全文依網址快取：網頁可能改版，跨次保留讓不同次執行對照同一份原文（主要理由），也省額度；抓不到也快取
- 快取：PgCache（PostgreSQL m6.fulltext_cache）；單元測試用 tests/_fakes.MemoryCache
- 全文很長（實測 5～11 萬字元），不整份交給 LLM
"""
import math
from typing import Protocol

import httpx

from core import pg_client, user_keys
from core.embeddings import embed
from modules.m6_grounding.config import settings

TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"


class FulltextCache(Protocol):
    async def get(self, url: str) -> tuple[bool, str | None]:
        """（有沒有快取, 內容）；內容 None＝之前抓不到。"""

    async def put(self, url: str, content: str | None) -> None:
        ...


class PgCache:
    """PostgreSQL 的 m6.fulltext_cache（db_setup/init/04_m6.sql）；連線池由呼叫端開啟（pg_client.open_pool）。"""

    async def get(self, url: str) -> tuple[bool, str | None]:
        async with pg_client.get_pool().connection() as conn:
            row = await (await conn.execute("SELECT content FROM m6.fulltext_cache WHERE url = %s", (url,))).fetchone()
        return (row is not None, row[0] if row else None)

    async def put(self, url: str, content: str | None) -> None:
        async with pg_client.get_pool().connection() as conn:
            await conn.execute(
                "INSERT INTO m6.fulltext_cache (url, content) VALUES (%s, %s) "
                "ON CONFLICT (url) DO UPDATE SET content = EXCLUDED.content, fetched_at = now()", (url, content))


async def tavily_extract(urls: list[str], *, client: httpx.AsyncClient | None = None,
                         api_key: str | None = None) -> dict[str, str | None]:
    """Tavily Extract：回傳 {網址: 全文}；抓不到的網址為 None。"""
    key = api_key or user_keys.tavily_key()   # 使用者帶來的金鑰；本機開發時用 .env（core/user_keys.py）
    if not key:
        raise RuntimeError("請在 .env 設定 TAVILY_API_KEY")
    async with (client or httpx.AsyncClient(timeout=90)) as c:
        resp = await c.post(TAVILY_EXTRACT_URL, json={"urls": urls, "extract_depth": "basic"},
                            headers={"Authorization": f"Bearer {key}"})
        resp.raise_for_status()
    data = resp.json()
    got: dict[str, str | None] = {u: None for u in urls}
    got.update({r.get("url"): r.get("raw_content") or None for r in data.get("results", [])})
    return got


async def get_fulltext(url: str, cache: FulltextCache, *, extract=tavily_extract) -> str | None:
    """先查快取；沒有才抓並寫回。內容去空白後少於 M6_MIN_FULLTEXT_CHARS 視同抓不到（None）。"""
    hit, content = await cache.get(url)
    if hit:
        return content
    try:
        content = (await extract([url])).get(url)
    except Exception:
        return None                     # 暫時的錯誤（429、逾時、斷線）不快取，下次再抓
    if content is not None and len("".join(content.split())) < settings.M6_MIN_FULLTEXT_CHARS:
        content = None
    await cache.put(url, content)
    return content


def chunk(text: str, size: int = settings.M6_CHUNK_CHARS) -> list[str]:
    """依段落（空行）切開，超過 size 的段落再依長度切。"""
    parts = []
    for para in (p.strip() for p in text.split("\n\n")):
        parts += [para[i:i + size] for i in range(0, len(para), size)] if para else []
    return parts


def _cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


async def top_passages(text: str, query: str, k: int = settings.M6_PASSAGES, *, embed_fn=embed) -> list[str]:
    """全文中和 query 最相關的 k 段（查詢與各段一次 embed；依餘弦相似度挑，維持原文順序）。"""
    parts = chunk(text)
    if not parts:
        return []
    vectors = await embed_fn([query, *parts])
    scores = [_cosine(vectors[0], v) for v in vectors[1:]]
    best = sorted(sorted(range(len(parts)), key=lambda i: -scores[i])[:k])
    return [parts[i] for i in best]
