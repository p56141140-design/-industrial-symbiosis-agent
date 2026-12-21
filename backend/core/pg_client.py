"""PostgreSQL 連線（工單存檔與模組 ⑥ 的全文快取共用）。

所有模組共用同一個非同步連線池（connection pool：預先開好幾條連線輪流使用，
不必每次查詢都重新連線）。連線字串只從 .env 的 DATABASE_URL 讀取。

資料庫內的分區（schema，見 db_setup/init_db.py）：
- langgraph       工單存檔（LangGraph checkpointer 的資料表；連線預設 search_path 指向這裡）
- m6              模組 6 的全文快取（fulltext_cache）
其他 schema 的資料表一律寫完整名稱（例如 m6.fulltext_cache）。

使用方式：
    啟動時  await open_pool()
    查詢時  async with get_pool().connection() as conn: ...
    關閉時  await close_pool()

注意（Windows）：psycopg 的非同步連線不支援 Windows 預設的 ProactorEventLoop
（它只會「做完才通知」，psycopg 需要「可以讀寫時就通知」），必須在
SelectorEventLoop 下執行：
    腳本  asyncio.run(main(), loop_factory=selector_loop_factory())
    後端  python -m uvicorn main:app --loop core.pg_client:new_event_loop
"""
import asyncio
import sys

from psycopg_pool import AsyncConnectionPool

from core.config import settings

# LangGraph 的 PostgreSQL checkpointer 要求連線為 autocommit，且關閉
# prepared statement（prepare_threshold=0）；其他用途也相容，故統一設定。
# search_path 讓 checkpointer 不帶 schema 名稱的資料表落在 langgraph schema。
_CONNECTION_KWARGS = {
    "autocommit": True,
    "prepare_threshold": 0,
    "options": "-c search_path=langgraph,public",
}

_pool: AsyncConnectionPool | None = None


def selector_loop_factory():
    """Windows 上回傳 SelectorEventLoop（psycopg 非同步模式需要）；其他平台用預設。"""
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop
    return None


def new_event_loop() -> asyncio.AbstractEventLoop:
    """給 uvicorn 用的事件迴圈工廠（Windows 上為 SelectorEventLoop）：
    python -m uvicorn main:app --loop core.pg_client:new_event_loop"""
    factory = selector_loop_factory()
    return factory() if factory else asyncio.new_event_loop()


def get_pool() -> AsyncConnectionPool:
    """回傳共用連線池；第一次呼叫時建立（尚未開啟，需 await open_pool()）。"""
    global _pool
    if _pool is None:
        if not settings.DATABASE_URL:
            raise RuntimeError(
                "DATABASE_URL 未設定：請在根目錄 .env 加入 "
                "DATABASE_URL=postgresql://帳號:密碼@主機:5432/資料庫名"
            )
        _pool = AsyncConnectionPool(
            settings.DATABASE_URL,
            kwargs=_CONNECTION_KWARGS,
            open=False,
        )
    return _pool


async def open_pool() -> None:
    await get_pool().open()


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
