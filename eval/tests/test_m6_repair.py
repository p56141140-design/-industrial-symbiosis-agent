"""Unit tests for 模組 6 的修正 agent（modules/m6_grounding/repair.py）。agent 換成假回答（FunctionModel），不呼叫 LLM。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m6_repair
"""
import unittest

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from modules.m3_tech_feasibility.schemas import CodeTrace, Evidence, ProposedTech, RunStats, WasteInput
from modules.m6_grounding.judge import CheckItem, ItemVerdict, RoundResult
from modules.m6_grounding.repair import RepairedItem, apply_repair, build_repair_prompt, repair, repair_agent
from tests._fakes import _out
from tools.web_search import SearchHit

W = WasteInput(waste_code="D-0902", description="測試污泥", process_code="370001", process_name="廢水處理程序")
URL = "https://www.moenv.gov.tw/a"


def _tech(i):
    return ProposedTech(tech_name=f"技術{i}", application=f"用途{i}", replaced_material="不確定", reason=f"理由{i}")


def _verdict(i):
    """⑥ 第一輪的結果：用途不支持（項目沒有證據）。"""
    item = CheckItem(idx=i, tech=_tech(i), snippets={})
    return RoundResult(outcome="不支持", item=item, verdict=ItemVerdict(item=i, application="不支持", evidence_verdicts=[], uncovered_sentences=[],
                                                                      explanation=f"第{i}項缺用途依據"),
                       evidence_checks=[], application_check="不支持")


URL2 = "https://www.moenv.gov.tw/b"
PAYWALL = "（這條證據的網址抓不到全文，可能是付費期刊；請改找摘要就直接寫到、或抓得到全文的來源）"


def _two_evidence_result(passages=None, tech=None):
    """兩條證據：證據 1 不支持（URL）、證據 2 全文無法取得（URL2）。"""
    t = tech or ProposedTech(tech_name="技術1", application="用途1", replaced_material="不確定", reason="理由1",
                             evidence=[Evidence(claim="說法甲", url=URL, quote="引句甲"),
                                       Evidence(claim="說法乙", url=URL2, quote="引句乙")])
    item = CheckItem(idx=1, tech=t, snippets={}, passages=dict(passages or {}))
    v = ItemVerdict(item=1, application="支持", evidence_verdicts=[], uncovered_sentences=[], explanation="說法甲原文沒寫")
    return item, RoundResult(outcome="不支持", item=item, verdict=v, evidence_checks=["不支持", "全文無法取得"],
                             application_check="支持")


class RepairPromptEvidenceTests(unittest.TestCase):
    """修正 agent 看得到逐條判斷、全文段落、全文抓不到的提示（子專案 2 追加 Task 4）。"""

    def test_prompt_shows_each_evidence_check(self):
        item, r = _two_evidence_result()
        text = build_repair_prompt(W, [item], {1: r})
        self.assertIn(f"證據 1：說法甲｜{URL}｜「引句甲」｜⑥：不支持", text)
        self.assertIn(f"證據 2：說法乙｜{URL2}｜「引句乙」｜⑥：全文無法取得", text)
        self.assertIn("用途：⑥：支持", text)

    def test_prompt_explains_unavailable_fulltext(self):
        item, r = _two_evidence_result()
        lines = build_repair_prompt(W, [item], {1: r}).splitlines()
        self.assertEqual([PAYWALL in ln for ln in lines if "證據 " in ln], [False, True])   # 只有全文無法取得的那條

    def test_prompt_includes_passages(self):
        item, r = _two_evidence_result(passages={URL: ["全文段落甲"]})
        self.assertIn(f"[全文段落] {URL}：全文段落甲", build_repair_prompt(W, [CheckItem(idx=1, tech=item.tech, snippets={})], {1: r}))

class RepairPromptUncoveredTests(unittest.TestCase):
    """修正 agent 看得到理由中未附證據的句子（計畫 2026-10-28 Task 3）。"""

    def test_prompt_lists_uncovered_sentences(self):
        item, r = _two_evidence_result()
        r.uncovered_sentences = ["添加比例可達 30%", "可降低成本"]
        self.assertIn("  - 理由中沒有證據的句子：「添加比例可達 30%」、「可降低成本」",
                      build_repair_prompt(W, [item], {1: r}))

    def test_prompt_omits_line_when_all_covered(self):
        item, r = _two_evidence_result()
        self.assertNotIn("理由中沒有證據的句子", build_repair_prompt(W, [item], {1: r}))

    def test_manual_says_how_to_handle_uncovered(self):
        from pathlib import Path
        from modules.m6_grounding import repair
        manual = (Path(repair.__file__).parent / "sop" / "repair.md").read_text(encoding="utf-8")
        self.assertIn("理由中沒有證據的句子", manual)


class ApplyRepairTests(unittest.TestCase):
    def test_gave_up_returns_none(self):
        self.assertIsNone(apply_repair(_tech(1), RepairedItem(item=1, reason="r", gave_up=True)))
        self.assertIsNone(apply_repair(_tech(1), RepairedItem(item=1, reason="r", evidence=[])))

    def test_prompt_has_verdicts_and_no_evidence_note(self):
        items = [CheckItem(idx=1, tech=_tech(1), snippets={}), CheckItem(idx=2, tech=_tech(2), snippets={})]
        text = build_repair_prompt(W, items, {1: _verdict(1), 2: None})
        for s in ("用途1", "第1項缺用途依據", "用途2", "原本沒有任何證據", "測試污泥"):
            self.assertIn(s, text)


class RepairPromptSnippetTests(unittest.TestCase):
    def test_prompt_includes_snippets(self):
        # 修正 agent 要看得到原本的摘要（docs/建置紀錄/模組6建置.md G4 的 4C；審查 Important 3）；去重在 check._items（Minor 6）
        item = CheckItem(idx=1, tech=_tech(1), snippets={URL: ["摘要原文甲", "摘要原文乙"]})
        text = build_repair_prompt(W, [item], {1: _verdict(1)})
        self.assertIn("摘要原文甲", text)
        self.assertIn("摘要原文乙", text)


class RepairRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_repair_shares_three_searches(self):
        async def search(query):
            return [SearchHit("政府報告", URL, "這種污泥可作為用途1的原料")]

        def fn(messages, info: AgentInfo):
            if not any(p.part_kind == "tool-return" for m in messages for p in m.parts):
                return ModelResponse(parts=[ToolCallPart("web_search", {"query": f"q{i}"}) for i in range(4)])
            return _out(info, {"items": [
                {"item": 1, "reason": "可作為用途1的原料", "evidence": [{"claim": "可作為用途1的原料", "url": URL,
                                                                     "quote": "可作為用途1的原料"}]},
                {"item": 2, "reason": "r", "gave_up": True}]})
        trace = CodeTrace()
        items = [CheckItem(idx=1, tech=_tech(1), snippets={}), CheckItem(idx=2, tech=_tech(2), snippets={})]
        with repair_agent.override(model=FunctionModel(fn)):
            got = await repair(W, items, {1: _verdict(1), 2: _verdict(2)}, RunStats(), trace, search)
        self.assertEqual(trace.log.count("repair"), 3)                  # 每題共 3 次
        self.assertEqual(list(got), [1])                               # 第 2 項放棄
        self.assertEqual((got[1].application, got[1].reason), ("用途1", "可作為用途1的原料"))


class RepairSopOrderTests(unittest.TestCase):
    def test_sop_orders_search_before_delete(self):
        from modules.m6_grounding.config import settings
        prompt = "".join(repair_agent._system_prompts)
        for text in ("先搜尋", "找不到才", "細節數字", "改寫成原文寫到的程度"):
            self.assertIn(text, prompt)
        self.assertEqual(settings.M6_REPAIR_SEARCHES, 3)


class RepairMissingItemTests(unittest.IsolatedAsyncioTestCase):
    """修正 agent 漏答某一項：還有重試就要它補答；最後一次接受不完整的答案並記下漏答（審查 Minor 2）。"""

    @staticmethod
    def _fix(i):
        return {"item": i, "reason": f"可作為用途{i}的原料",
                "evidence": [{"claim": f"可作為用途{i}的原料", "url": URL, "quote": f"可作為用途{i}的原料"}]}

    async def _run(self, fn):
        async def search(query):
            return [SearchHit("政府報告", URL, "可作為用途1的原料；可作為用途2的原料")]
        trace = CodeTrace()
        items = [CheckItem(idx=1, tech=_tech(1), snippets={}), CheckItem(idx=2, tech=_tech(2), snippets={})]
        with repair_agent.override(model=FunctionModel(fn)):
            got = await repair(W, items, {1: _verdict(1), 2: _verdict(2)}, RunStats(), trace, search)
        return got, trace

    def _searched_then(self, answer):
        def fn(messages, info: AgentInfo):
            if not any(p.part_kind == "tool-return" for m in messages for p in m.parts):
                return ModelResponse(parts=[ToolCallPart("web_search", {"query": "q"})])
            return _out(info, answer(messages))
        return fn

    async def test_missing_item_is_asked_again(self):
        retried = lambda ms: any(p.part_kind == "retry-prompt" for m in ms for p in m.parts)  # noqa: E731
        got, trace = await self._run(self._searched_then(
            lambda ms: {"items": [self._fix(1), self._fix(2)] if retried(ms) else [self._fix(1)]}))
        self.assertEqual(sorted(got), [1, 2])
        self.assertEqual(trace.failures, [])

    async def test_still_missing_is_accepted_and_recorded(self):
        got, trace = await self._run(self._searched_then(lambda ms: {"items": [self._fix(1)]}))
        self.assertEqual(list(got), [1])                               # 不讓修正整個失敗
        self.assertEqual([f["role"] for f in trace.failures], ["repair"])
        self.assertIn("[2]", trace.failures[0]["error"])


if __name__ == "__main__":
    unittest.main()
