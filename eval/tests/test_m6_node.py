"""模組 ⑥ node 的報告結果：通過／需人工確認／不通過。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from core.contracts import (
    CodeTechResult, RegulationCheckResult, RegulationFinding, Source, TechCandidate, TechFeasibilityResult,
)
from modules.m6_grounding.regulation import check_regulation_sources
from modules.m6_grounding.node import node


def _cand(grounding, name="T"):
    return TechCandidate(
        tech_name=name, application="用途", replaced_material="水泥", reason="理由",
        sources=[Source(source_type="llm_inference", reference="m3")], grounding=grounding)


def _state(*groundings):
    result = CodeTechResult(waste_code="D-0299", candidates=[_cand(g, f"T{i}") for i, g in enumerate(groundings)])
    return {"tech_feasibility": TechFeasibilityResult(results=[result])}


class OutcomeTest(unittest.TestCase):
    def test_outcome_fail_when_any_unsupported(self):
        # 有一項沒有來源支持，即使其他項要人工確認也是不通過
        rep = node(_state("沒有來源支持", "全文無法取得", None))["grounding"]
        self.assertEqual(rep.outcome, "不通過")

    def test_outcome_needs_review_when_unavailable_or_unchecked(self):
        for g in ("全文無法取得", None):
            rep = node(_state("通過", g))["grounding"]
            self.assertEqual(rep.outcome, "需人工確認")

    def test_outcome_pass_when_all_passed(self):
        rep = node(_state("通過", "修正後通過"))["grounding"]
        self.assertEqual(rep.outcome, "通過")
        self.assertEqual(rep.issues, [])

    def test_outcome_fail_when_no_items(self):
        rep = node({"tech_feasibility": None})["grounding"]
        self.assertEqual(rep.outcome, "不通過")


if __name__ == "__main__":
    unittest.main()


def _finding(grounding=None, refs=(), reason=None, code="D-0299"):
    return RegulationFinding(
        waste_code=code, tech_name="燒結", product_use="磚", verdict="未見明顯牴觸", reasons=["說明"], authority="未查到",
        applicable_item="未查到", procedure="未查到", effective="未查到",
        sources=[Source(source_type=t, reference=r) for t, r in refs], grounding=grounding, grounding_reason=reason)


class RegulationSourceTests(unittest.TestCase):
    KNOWN = {"廢棄物清理法#第39條"}

    def test_no_regulation_source(self):
        self.assertEqual(check_regulation_sources(_finding(), self.KNOWN), "沒有引用任何法規條文")

    def test_unknown_chunk_is_unsupported(self):
        reason = check_regulation_sources(_finding(refs=[("regulation", "某法#第1條")]), self.KNOWN)
        self.assertIn("不在法規資料庫", reason)

    def test_case_only_is_unsupported(self):
        f = _finding(refs=[("case_db", "案例:甲廠")])
        self.assertEqual(check_regulation_sources(f, self.KNOWN), "沒有引用任何法規條文")

    def test_known_chunk_passes(self):
        f = _finding(refs=[("regulation", "某法#第1條"), ("regulation", "廢棄物清理法#第39條")])
        self.assertIsNone(check_regulation_sources(f, self.KNOWN))


class AggregateTests(unittest.TestCase):
    def test_node_aggregates_m3_and_m4(self):
        state = {**_state("通過"), "scenario": 2,
                 "regulation": RegulationCheckResult(findings=[_finding("沒有來源支持", reason="沒有引用任何法規條文")])}
        rep = node(state)["grounding"]
        self.assertEqual([i.module for i in rep.items], ["m3", "m4"])
        self.assertEqual(rep.outcome, "不通過")
        self.assertEqual(rep.issues, ["m4：D-0299 的「燒結（磚）」：沒有來源支持－沒有引用任何法規條文"])

    def test_scenario3_only_m4(self):
        state = {**_state("沒有來源支持"), "scenario": 3,
                 "regulation": RegulationCheckResult(findings=[_finding("退回後通過")])}
        rep = node(state)["grounding"]
        self.assertEqual([i.module for i in rep.items], ["m4"])
        self.assertEqual(rep.outcome, "通過")
