"""Unit tests for 模組 6 的全文後備（modules/m6_grounding/fulltext.py）：快取、Tavily Extract、挑相關段落。
不連網路（假 extract、假 embedding、httpx MockTransport）。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m6_fulltext
"""
import json
import unittest

import httpx

from modules.m6_grounding.config import settings
from tests._fakes import MemoryCache
from modules.m6_grounding.fulltext import chunk, get_fulltext, tavily_extract, top_passages

URL = "https://www.moenv.gov.tw/report.pdf"
LONG = "這是一段很長的全文內容。" * 50


class FakeExtract:
    def __init__(self, content):
        self.content, self.calls = content, 0

    async def __call__(self, urls):
        self.calls += 1
        return {u: self.content for u in urls}


class FulltextCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_cache_hit_skips_second_extract(self):
        cache, extract = MemoryCache(), FakeExtract(LONG)
        self.assertEqual(await get_fulltext(URL, cache, extract=extract), LONG)
        self.assertEqual(await get_fulltext(URL, cache, extract=extract), LONG)
        self.assertEqual(extract.calls, 1)

    async def test_failed_fetch_is_cached(self):
        cache, extract = MemoryCache(), FakeExtract(None)
        self.assertIsNone(await get_fulltext(URL, cache, extract=extract))
        self.assertIsNone(await get_fulltext(URL, cache, extract=extract))
        self.assertEqual(extract.calls, 1)
        self.assertEqual(await cache.get(URL), (True, None))

    async def test_blank_fulltext_counts_as_unavailable(self):
        cache = MemoryCache()
        self.assertIsNone(await get_fulltext(URL, cache, extract=FakeExtract("   \n ")))
        short = "很短" * 10
        self.assertLess(len(short), settings.M6_MIN_FULLTEXT_CHARS)
        self.assertIsNone(await get_fulltext("https://www.moenv.gov.tw/b", cache, extract=FakeExtract(short)))


class TransientErrorTests(unittest.IsolatedAsyncioTestCase):
    async def test_extract_error_is_not_cached(self):
        # 暫時的錯誤（429、逾時、斷線）不能被快取成「全文無法取得」，否則之後每次執行都沿用（審查 Important 1）
        calls = {"n": 0}

        async def flaky(urls):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("429 Too Many Requests")
            return {u: LONG for u in urls}
        cache = MemoryCache()
        self.assertIsNone(await get_fulltext(URL, cache, extract=flaky))
        self.assertEqual(await cache.get(URL), (False, None))
        self.assertEqual(await get_fulltext(URL, cache, extract=flaky), LONG)


class PassageTests(unittest.IsolatedAsyncioTestCase):
    def test_chunk_splits_long_paragraphs(self):
        parts = chunk("第一段\n\n" + "字" * 2000, size=800)
        self.assertEqual(parts[0], "第一段")
        self.assertTrue(all(len(p) <= 800 for p in parts))
        self.assertEqual(sum(len(p) for p in parts[1:]), 2000)

    async def test_top_passages_picks_most_similar(self):
        text = "\n\n".join(["段落甲", "段落乙", "段落丙提到水泥原料", "段落丁"])

        async def fake_embed(texts):
            # 第 1 個是查詢；和查詢最像的是含「水泥」的段落
            return [[1.0, 0.0] if ("水泥" in t or t == "查詢") else [0.0, 1.0] for t in texts]
        got = await top_passages(text, "查詢", k=1, embed_fn=fake_embed)
        self.assertEqual(got, ["段落丙提到水泥原料"])

    async def test_top_passages_keeps_original_order(self):
        text = "\n\n".join(["A水泥", "B", "C水泥"])

        async def fake_embed(texts):
            return [[1.0, 0.0] if ("水泥" in t or t == "查詢") else [0.0, 1.0] for t in texts]
        self.assertEqual(await top_passages(text, "查詢", k=2, embed_fn=fake_embed), ["A水泥", "C水泥"])


class TavilyExtractTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_and_parse(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"], seen["body"] = str(request.url), json.loads(request.content)
            return httpx.Response(200, json={"results": [{"url": URL, "raw_content": "全文"}],
                                             "failed_results": [{"url": "https://x.gov/y", "error": "Failed to fetch url"}]})
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        got = await tavily_extract([URL, "https://x.gov/y"], client=client, api_key="tvly-test")
        self.assertEqual(got, {URL: "全文", "https://x.gov/y": None})
        self.assertEqual(seen["url"], "https://api.tavily.com/extract")
        self.assertEqual(seen["body"], {"urls": [URL, "https://x.gov/y"], "extract_depth": "basic"})


if __name__ == "__main__":
    unittest.main()
