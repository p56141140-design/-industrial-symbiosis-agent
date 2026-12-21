"""Unit tests for tools/web_search.py（網址過濾、次數分配、搜尋紀錄、Tavily 呼叫）。不連網路。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_web_search
"""
import json
import unittest

import httpx

from tools.web_search import (
    ALLOWED_DOMAINS, SNIPPET_CHARS, TAVILY_INCLUDE_DOMAINS, SearchBudget, SearchHit, SearchLog, SearchRecord, Snippet,
    is_allowed, search_for_agent, tavily_search,
)

HITS = [
    SearchHit("政府報告", "https://www.moenv.gov.tw/report", "政府內容"),
    SearchHit("期刊論文", "https://www.mdpi.com/2071-1050/1/1", "期刊內容"),
    SearchHit("部落格", "https://blog.example.com/post", "部落格內容"),
    SearchHit("再利用許可", "https://rms.moenv.gov.tw/RMS/case/1", "許可內容"),
]


async def fake_search(query):
    return HITS


class AllowListTests(unittest.TestCase):
    def test_government_and_journals_pass(self):
        for url in ("https://www.moenv.gov.tw/x", "https://www.epa.gov/x", "https://ec.europa.eu/x",
                    "https://doi.org/10.1/abc", "https://www.sciencedirect.com/x", "https://link.springer.com/x",
                    "https://onlinelibrary.wiley.com/x", "https://www.mdpi.com/x", "https://www.airitilibrary.com/x",
                    "https://www.tandfonline.com/x", "https://pubs.acs.org/x", "https://www.scielo.br/x",
                    "https://www.researchgate.net/x", "https://pdfs.semanticscholar.org/x",
                    "https://www.materialsnet.com.tw/x", "https://epti.ftis.org.tw/x", "https://riw.tgpf.org.tw/x"):
            with self.subTest(url=url):
                self.assertTrue(is_allowed(url))

    def test_others_blocked(self):
        for url in ("https://blog.example.com/x", "https://rms.moenv.gov.tw/RMS/", "https://riw.moenv.gov.tw/x",
                    "https://riw.epa.gov.tw/x", "https://rms.moenv.gov.tw.evil.com/x", "https://notgov.tw/x",
                    "ftp://www.moenv.gov.tw/x", "某網站", "https://patents.google.com/x", "https://www.suoyi-group.com/x"):
            with self.subTest(url=url):
                self.assertFalse(is_allowed(url))


class BudgetTests(unittest.TestCase):
    def test_quota_per_role(self):
        budget = SearchBudget({"tech": 2, "consultant": 1})
        self.assertEqual([budget.take("tech") for _ in range(3)], [True, True, False])
        self.assertTrue(budget.take("consultant"))
        self.assertFalse(budget.take("manager"))                 # 沒有分配的角色不能查


class SearchForAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_filters_and_logs(self):
        log = SearchLog()
        text = await search_for_agent("tech", "某成分 含水率", SearchBudget({"tech": 1}), log, search=fake_search)
        self.assertIn("https://www.moenv.gov.tw/report", text)
        self.assertIn("https://www.mdpi.com/2071-1050/1/1", text)
        self.assertNotIn("blog.example.com", text)
        self.assertNotIn("rms.moenv.gov.tw", text)
        rec = log.records[0]
        self.assertEqual((rec.role, rec.query), ("tech", "某成分 含水率"))
        self.assertEqual(len(rec.kept), 2)
        self.assertEqual(len(rec.dropped), 2)
        self.assertEqual(log.kept_urls(), {"https://www.moenv.gov.tw/report", "https://www.mdpi.com/2071-1050/1/1"})

    async def test_record_keeps_truncated_snippets(self):
        # agent 看到的摘要（截到 SNIPPET_CHARS）存進紀錄，⑥ 比對引句用
        async def long_hit(query):
            return [SearchHit("長文", "https://www.moenv.gov.tw/long", "字" * 3000)]
        log = SearchLog()
        await search_for_agent("tech", "q", SearchBudget({"tech": 1}), log, search=long_hit)
        [hit] = log.records[0].hits
        self.assertEqual((hit.url, hit.title, len(hit.text)), ("https://www.moenv.gov.tw/long", "長文", SNIPPET_CHARS))
        self.assertEqual(SNIPPET_CHARS, 1500)

    async def test_out_of_quota_does_not_search(self):
        log, budget = SearchLog(), SearchBudget({"tech": 0})
        text = await search_for_agent("tech", "q", budget, log, search=fake_search)
        self.assertIn("搜尋次數已用完", text)
        self.assertEqual(log.count(), 0)

    async def test_search_failure_is_logged_and_reported(self):
        async def broken(query):
            raise httpx.ConnectError("down")
        log = SearchLog()
        text = await search_for_agent("waste", "q", SearchBudget({"waste": 1}), log, search=broken)
        self.assertIn("搜尋失敗", text)
        self.assertEqual(log.records[0].error, "ConnectError")
        self.assertEqual(log.count("waste"), 1)                  # 失敗也算用掉一次

    async def test_no_allowed_results(self):
        async def only_blogs(query):
            return [HITS[2]]
        text = await search_for_agent("tech", "q", SearchBudget({"tech": 1}), SearchLog(), search=only_blogs)
        self.assertIn("沒有找到政府、期刊、學術平台、臺灣法人／基金會網站的結果", text)


class SnippetLogTests(unittest.TestCase):
    URL = "https://www.moenv.gov.tw/a"

    def test_snippets_skip_failed_attempts(self):
        failed_only = "https://www.mdpi.com/failed"
        log = SearchLog(records=[
            SearchRecord("tech", "q1", [self.URL, failed_only], hits=[Snippet(self.URL, "t", "失敗那次的摘要"),
                                                                   Snippet(failed_only, "t", "x")],
                         failed_attempt=True),
            SearchRecord("tech", "q2", [self.URL], hits=[Snippet(self.URL, "t", "正常那次的摘要")]),
        ])
        self.assertEqual(log.snippets_for(self.URL), ["正常那次的摘要"])
        self.assertNotIn(failed_only, log.kept_urls())
        self.assertIn(self.URL, log.kept_urls())

    def test_refund_returns_quota(self):
        budget = SearchBudget({"tech": 1})
        self.assertTrue(budget.take("tech"))
        budget.refund("tech", 1)
        self.assertTrue(budget.take("tech"))
        self.assertFalse(budget.take("tech"))

    def test_used_counts_takes_minus_refunds(self):
        budget = SearchBudget({"tech": 3})
        budget.take("tech")
        budget.take("tech")
        self.assertEqual(budget.used("tech"), 2)
        budget.refund("tech", 1)
        self.assertEqual((budget.used("tech"), budget.used("other")), (1, 0))


class TavilyTests(unittest.IsolatedAsyncioTestCase):
    async def test_requires_key(self):
        # tests/__init__.py 已把 TAVILY_API_KEY 設成空字串
        with self.assertRaises(RuntimeError):
            await tavily_search("q")

    async def test_request_and_parse(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["auth"] = request.headers["Authorization"]
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json={"results": [
                {"title": "t", "url": "https://www.moenv.gov.tw/a", "content": "c"}]})
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        hits = await tavily_search("查詢", client=client, api_key="tvly-test")
        self.assertEqual(hits, [SearchHit("t", "https://www.moenv.gov.tw/a", "c")])
        self.assertEqual(seen["auth"], "Bearer tvly-test")
        self.assertEqual(seen["body"]["query"], "查詢")
        self.assertIn("rms.moenv.gov.tw", seen["body"]["exclude_domains"])
        # 搜尋時就限定白名單網域（2026-10-24 實測 Tavily 支援後綴篩選）
        self.assertTrue(TAVILY_INCLUDE_DOMAINS)
        self.assertEqual(seen["body"]["include_domains"], list(ALLOWED_DOMAINS))


if __name__ == "__main__":
    unittest.main()
