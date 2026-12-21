"""Unit tests for 模組 6 的引句比對（modules/m6_grounding/quotes.py）與 ③ 的當場檢查（子專案 2）。不連網路、不呼叫 LLM。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m6_quotes
"""
import unittest

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from modules.m3_tech_feasibility import node as m3
from modules.m3_tech_feasibility.agents import output_for, structured, tech_agent
from modules.m3_tech_feasibility.schemas import Evidence, ProposalList, ProposedTech, WasteInput
from modules.m6_grounding.quotes import bad_evidence, normalize, strip_bad_evidence
from tests._fakes import _json, _out
from tools.web_search import SearchHit, SearchLog, SearchRecord, Snippet

URL_A = "https://www.moenv.gov.tw/a"
URL_B = "https://www.mdpi.com/b"
TECH_OUT = output_for("tech", ProposalList)
# 修正輪的訊息計數依 JSON 文字輸出（Claude 的 PromptedOutput）寫成；工具輸出會多一則輸出工具的回傳
PROMPTED_OUT = structured("anthropic:claude", ProposalList)


def _tech(*evidence):
    return ProposedTech(tech_name="t", application="a", replaced_material="不確定", reason="r", evidence=list(evidence))


def _log(*snips):
    return SearchLog(records=[SearchRecord("tech", f"q{i}", [s.url], hits=[s]) for i, s in enumerate(snips)])


class QuoteMatchTests(unittest.TestCase):
    def test_quote_match_ignores_whitespace_and_width(self):
        log = _log(Snippet(URL_A, "t", "污泥中ＣａＦ２ 含量\n約 80 % ，可作為原料"))
        self.assertEqual(normalize("ＣａＦ２ 含量\n約 80 %"), normalize("caf2含量約80%"))
        self.assertEqual(bad_evidence(_tech(Evidence(claim="含氟高", url=URL_A, quote="CaF2含量約80%")), log), [])

    def test_quote_found_in_any_snippet_of_same_url(self):
        log = _log(Snippet(URL_A, "t", "第一段摘要"), Snippet(URL_A, "t", "第二段摘要提到可作水泥原料"))
        self.assertEqual(bad_evidence(_tech(Evidence(claim="c", url=URL_A, quote="可作水泥原料")), log), [])

    def test_quote_from_other_url_is_bad(self):
        log = _log(Snippet(URL_A, "t", "可作水泥原料"), Snippet(URL_B, "t", "別的內容"))
        wrong = Evidence(claim="c", url=URL_B, quote="可作水泥原料")
        self.assertEqual(bad_evidence(_tech(wrong), log), [wrong])

    def test_url_not_searched_is_bad(self):
        made_up = Evidence(claim="c", url="https://www.made-up.gov.tw/x", quote="可作水泥原料")
        self.assertEqual(bad_evidence(_tech(made_up), _log(Snippet(URL_A, "t", "可作水泥原料"))), [made_up])

    def test_strip_keeps_good_evidence(self):
        good = Evidence(claim="c", url=URL_A, quote="可作水泥原料")
        tech = _tech(good, Evidence(claim="c2", url=URL_A, quote="摘要沒有這句"))
        strip_bad_evidence(tech, _log(Snippet(URL_A, "t", "可作水泥原料")))
        self.assertEqual(tech.evidence, [good])


def _input():
    return WasteInput(waste_code="D-0902", description="測試污泥", process_code="370001", process_name="廢水處理程序")


class ShortQuoteTests(unittest.TestCase):
    def test_too_short_quote_is_bad(self):
        # 只有空白的引句正規化後是空字串，任何摘要都「找得到」；太短的引句也一樣（審查 Minor 1，升為 Important）
        log = _log(Snippet(URL_A, "t", "這種污泥可作水泥原料，含鈣高"))
        for quote in ("   ", "水泥", "可作水泥"):
            e = Evidence(claim="c", url=URL_A, quote=quote)
            with self.subTest(quote=quote):
                self.assertEqual(bad_evidence(_tech(e), log), [e])
        ok = Evidence(claim="c", url=URL_A, quote="可作水泥原料，含鈣高")
        self.assertEqual(bad_evidence(_tech(ok), log), [])


class FixTurnRoleTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_searching_roles_get_a_fix_turn(self):
        # 引句修正輪只給會搜尋的角色；manager、decider 重交整份輸出可能改掉決定，直接拿掉錯的引句（審查 Minor 5，升為 Important）
        from pydantic_ai import Agent
        from modules.m3_tech_feasibility.agents import run_role
        from modules.m3_tech_feasibility.schemas import M3Deps, ProposalList, RunStats
        from tools.web_search import SearchBudget
        calls = {"n": 0}

        def fn(messages, info: AgentInfo):
            calls["n"] += 1
            return _json({"proposals": [{"tech_name": "t", "application": "a", "replaced_material": "x", "reason": "r",
                                          "evidence": [{"claim": "c", "url": URL_A, "quote": "摘要裡沒有的句子喔"}]}]})
        agent = Agent(FunctionModel(fn), output_type=ProposalList)
        for role, expected_calls in (("decider", 1), ("tech", 2)):
            calls["n"] = 0
            deps = M3Deps(role=role, budget=SearchBudget({}), log=_log(Snippet(URL_A, "t", "可作水泥原料")))
            r = await run_role(agent, "p", deps, RunStats(), role=role)
            with self.subTest(role=role):
                self.assertEqual(calls["n"], expected_calls)
                self.assertEqual(r.output.proposals[0].evidence, [])


class FailedRunBookkeepingTests(unittest.IsolatedAsyncioTestCase):
    """失敗的執行要記進失敗紀錄、搜尋標 failed_attempt 並歸還次數（審查 Minor 3、Minor 4）。"""

    BAD = {"proposals": [{"tech_name": "t", "application": "a", "replaced_material": "x", "reason": "r",
                           "evidence": [{"claim": "c", "url": URL_A, "quote": "摘要裡沒有的句子喔"}]}]}

    @staticmethod
    def _deps(quota):
        from modules.m3_tech_feasibility.schemas import M3Deps
        from tools.web_search import SearchBudget
        return M3Deps(role="tech", budget=SearchBudget({"tech": quota}), log=SearchLog())

    async def test_quote_fix_failure_is_recorded_and_refunded(self):
        from modules.m3_tech_feasibility.agents import run_role
        from modules.m3_tech_feasibility.schemas import RunStats

        async def search(query):
            return [SearchHit("政府報告", URL_A, "這種污泥可作水泥原料")]

        def fn(messages, info: AgentInfo):
            fix_turn = sum(m.kind == "request" for m in messages) > 2      # 第 1 次回答之後的修正輪
            searched = sum(p.part_kind == "tool-return" for m in messages for p in m.parts)
            if not fix_turn and searched == 0 or fix_turn and searched == 1:
                return ModelResponse(parts=[ToolCallPart("web_search", {"query": f"q{searched}"})])
            if fix_turn:
                raise RuntimeError("修正輪失敗")
            return _out(info, self.BAD)

        deps, failures = self._deps(2), []
        deps.search = search
        with tech_agent.override(model=FunctionModel(fn)):
            r = await run_role(tech_agent, "p", deps, RunStats(), role="tech", output_type=PROMPTED_OUT, failures=failures)
        self.assertEqual(r.output.proposals[0].evidence, [])                 # 仍拿掉錯的引句、不讓整題失敗
        self.assertEqual([(f["role"], f["attempt"]) for f in failures], [("tech", "引句修正輪")])
        self.assertIn("修正輪失敗", failures[0]["error"])
        self.assertEqual([rec.failed_attempt for rec in deps.log.records], [False, True])
        self.assertEqual(deps.budget.used("tech"), 1)                       # 修正輪那次還回來

    async def test_timeout_during_search_refunds_quota(self):
        import asyncio
        from unittest.mock import patch
        from modules.m3_tech_feasibility import agents
        from modules.m3_tech_feasibility.schemas import RunStats
        calls = {"search": 0}

        async def search(query):
            calls["search"] += 1
            if calls["search"] == 1:
                await asyncio.sleep(5)                                       # 第 1 次執行停在搜尋途中逾時
            return [SearchHit("政府報告", URL_A, "這種污泥可作水泥原料")]

        def fn(messages, info: AgentInfo):
            if not any(p.part_kind == "tool-return" for m in messages for p in m.parts):
                return ModelResponse(parts=[ToolCallPart("web_search", {"query": "q"})])
            return _out(info, {"proposals": []})

        async def no_wait(sec):
            pass
        deps = self._deps(1)
        deps.search = search
        with tech_agent.override(model=FunctionModel(fn)), patch.object(agents, "_wait", no_wait), \
                patch.object(agents, "run_total_sec", lambda role: 0.3):
            await agents.run_role(tech_agent, "p", deps, RunStats(), role="tech", output_type=TECH_OUT, failures=[])
        # 沒歸還的話，第 2 次執行的額度已用完，查不到、也沒有紀錄
        self.assertEqual(calls["search"], 2)
        self.assertEqual([rec.failed_attempt for rec in deps.log.records], [False])


class OnTheSpotCheckTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_then_strip_instead_of_failing(self):
        # 提案角色每次都交出一句錯的引句：先被要求修，重試用完後不讓整題失敗，拿掉錯的、保留對的
        calls = {"answers": 0}

        async def search(query):
            return [SearchHit("政府報告", URL_A, "這種污泥可作水泥原料")]

        def fn(messages, info: AgentInfo):
            if not any(p.part_kind == "tool-return" for m in messages for p in m.parts):
                return ModelResponse(parts=[ToolCallPart("web_search", {"query": "q"})])
            calls["answers"] += 1
            tech = {"tech_name": "t", "application": "水泥原料", "replaced_material": "黏土", "reason": "r",
                    "evidence": [{"claim": "可作水泥原料", "url": URL_A, "quote": "可作水泥原料"},
                                 {"claim": "強度高", "url": URL_A, "quote": "摘要裡沒有的句子"}]}
            return _out(info, {"proposals": [tech]})

        from modules.m3_tech_feasibility.agents import run_role
        from modules.m3_tech_feasibility.schemas import M3Deps, RunStats
        from tools.web_search import SearchBudget
        deps, failures = M3Deps(role="tech", budget=SearchBudget({"tech": 2}), log=SearchLog(), search=search), []
        with tech_agent.override(model=FunctionModel(fn)):
            r = await run_role(tech_agent, "p", deps, RunStats(), role="tech", output_type=TECH_OUT, failures=failures)
        self.assertGreater(calls["answers"], 1)                      # 有被要求修
        self.assertEqual(failures, [])                               # 不是靠外層重試
        self.assertEqual([e.quote for e in r.output.proposals[0].evidence], ["可作水泥原料"])


if __name__ == "__main__":
    unittest.main()
