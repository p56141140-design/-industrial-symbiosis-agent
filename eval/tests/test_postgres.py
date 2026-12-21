"""需要本機 PostgreSQL 的整合測試（db_setup/init_db.py 執行過）：
- 工單存檔：流程暫停 → 「伺服器重開」（關掉連線池、重建 graph）→ 從原站繼續
- 模組 6 的全文快取
LLM 一律換成假回答（不花錢）。資料庫沒準備好時整組自動略過並說明原因。
"""
import asyncio
import sys
import unittest
import uuid

from tests._fakes import auto_answer, fake_models, new_state

import psycopg
from langgraph.types import Command

from core import pg_client
from core.config import settings
from orchestrator.graph import build_graph, postgres_checkpointer


def _db_ready() -> str | None:
    """None 表示可以測；否則回傳略過的原因。"""
    if not settings.DATABASE_URL:
        return "DATABASE_URL 未設定"
    try:
        with psycopg.connect(settings.DATABASE_URL, connect_timeout=3) as conn:
            found = conn.execute("SELECT 1 FROM information_schema.tables "
                                 "WHERE table_schema = 'langgraph' AND table_name = 'checkpoints'").fetchone()
    except Exception as exc:
        return f"連不上 PostgreSQL：{type(exc).__name__}"
    return None if found else "資料表尚未建立：請先執行 python db_setup/init_db.py"


_SKIP_REASON = _db_ready()
_old_policy = None


def setUpModule():
    # psycopg 非同步模式在 Windows 需要 SelectorEventLoop（見 core/pg_client.py）
    global _old_policy
    if sys.platform == "win32":
        _old_policy = asyncio.get_event_loop_policy()
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def tearDownModule():
    if _old_policy is not None:
        asyncio.set_event_loop_policy(_old_policy)


def _m6_ready() -> str | None:
    """模組 6 的全文快取表是否已建立（None＝可以測）。"""
    if _SKIP_REASON:
        return _SKIP_REASON
    with psycopg.connect(settings.DATABASE_URL, connect_timeout=3) as conn:
        found = conn.execute("SELECT 1 FROM information_schema.tables "
                             "WHERE table_schema = 'm6' AND table_name = 'fulltext_cache'").fetchone()
    return None if found else "m6.fulltext_cache 尚未建立：請先執行 python db_setup/init_db.py"


_M6_SKIP_REASON = _m6_ready()


@unittest.skipIf(_M6_SKIP_REASON, _M6_SKIP_REASON or "")
class FulltextCacheTests(unittest.IsolatedAsyncioTestCase):
    """模組 6 的全文快取：寫入後讀得回來；抓不到（None）也快取。"""

    async def asyncSetUp(self):
        await pg_client.open_pool()
        self.url = f"https://test.example.gov/{uuid.uuid4()}"

    async def asyncTearDown(self):
        async with pg_client.get_pool().connection() as conn:
            await conn.execute("DELETE FROM m6.fulltext_cache WHERE url = %s", (self.url,))
        await pg_client.close_pool()

    async def test_pg_cache_round_trip(self):
        from modules.m6_grounding.fulltext import PgCache
        cache = PgCache()
        self.assertEqual(await cache.get(self.url), (False, None))
        await cache.put(self.url, "全文內容")
        self.assertEqual(await cache.get(self.url), (True, "全文內容"))
        await cache.put(self.url, None)
        self.assertEqual(await cache.get(self.url), (True, None))


@unittest.skipIf(_SKIP_REASON, _SKIP_REASON or "")
class CheckpointerRestartTests(unittest.IsolatedAsyncioTestCase):
    async def test_paused_run_survives_restart_and_resumes_at_same_station(self):
        run_id = f"test-restart-{uuid.uuid4()}"
        config = {"configurable": {"thread_id": run_id}}
        try:
            with fake_models(scenario=2):
                # 第一次「開機」：跑到 ① 暫停
                await pg_client.open_pool()
                out = await build_graph(postgres_checkpointer()).ainvoke(new_state(run_id), config)
                first_prompt = out["__interrupt__"][0].value
                await pg_client.close_pool()   # 模擬伺服器關閉：記憶體中的東西全部消失

                # 第二次「開機」：新的連線池、新的 graph，只靠 PostgreSQL 裡的工單繼續
                await pg_client.open_pool()
                graph = build_graph(postgres_checkpointer())
                self.assertEqual((await graph.aget_state(config)).next, ("m1",))   # 停在 ①

                path, payload = [], Command(resume=auto_answer(first_prompt))
                for _ in range(10):
                    interrupted = None
                    async for update in graph.astream(payload, config, stream_mode="updates"):
                        for key, value in update.items():
                            if key == "__interrupt__":
                                interrupted = value[0].value
                            else:
                                path.append(key)
                    if interrupted is None:
                        break
                    payload = Command(resume=auto_answer(interrupted))
                final = (await graph.aget_state(config)).values
            self.assertNotIn("route", path)                     # 前面跑過的站不重來
            self.assertEqual(path[0], "m1")
            self.assertEqual(final["status"], "completed")
        finally:
            await postgres_checkpointer().adelete_thread(run_id)
            await pg_client.close_pool()


if __name__ == "__main__":
    unittest.main()
