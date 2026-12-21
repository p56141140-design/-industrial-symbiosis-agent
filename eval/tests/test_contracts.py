"""Unit tests for backend/core/contracts.py -- 跨模組交接格式能正常建立，
填錯（缺來源、空字串、負數量）會被擋下。No network calls, no LLM.

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_contracts
"""
import sys
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from pydantic import ValidationError  # noqa: E402

from core.contracts import (  # noqa: E402
    REQUIRED_FIELDS,
    SOURCE_TYPE_LABELS,
    GroundingReport,
    RequiredInfo,
    CodeTechResult,
    Source,
    TechCandidate,
    TechFeasibilityResult,
    WasteRequiredInfo,
    DESCRIPTIVE_FIELDS,
    MAX_TECH_PER_CODE,
    UNKNOWN_MATERIAL,
)

USER = Source(source_type="user_provided", reference="m1 訪談第 2 輪")


def _full_waste(code="D-0299"):
    return WasteRequiredInfo(
        waste_code=code,
        process_code="220001",
        sources={f: [USER] for f in REQUIRED_FIELDS},
    )


class ProcessCodeFormatTests(unittest.TestCase):
    def test_process_code_must_be_six_digits(self):
        for bad in ("P-01", "80999", "射出成型"):
            with self.subTest(code=bad), self.assertRaises(ValidationError):
                WasteRequiredInfo(waste_code="D-0299", process_code=bad,
                                  sources={"waste_code": [USER], "process_code": [USER]})


class SourceTests(unittest.TestCase):
    def test_every_source_type_has_a_label(self):
        from typing import get_args
        from core.contracts import SourceType
        self.assertEqual(set(get_args(SourceType)), set(SOURCE_TYPE_LABELS))

    def test_placeholder_and_llm_inference_are_recognizable(self):
        self.assertTrue(Source(source_type="placeholder", reference="data/placeholders/assumptions.yaml").is_placeholder)
        self.assertTrue(Source(source_type="llm_inference", reference="m3 辯論第 1 輪").is_llm_inference)
        self.assertFalse(USER.is_placeholder)

    def test_unknown_source_type_rejected(self):
        with self.assertRaises(ValidationError):
            Source(source_type="wikipedia", reference="x")

    def test_empty_reference_rejected(self):
        with self.assertRaises(ValidationError):
            Source(source_type="regulation", reference="")

    def test_source_claim_and_check_optional(self):
        # 子專案 2 追加：來源標出支持哪一句與 ⑥ 的判斷；舊的 JSON 沒有這兩欄仍能讀
        old_json = '{"source_type": "web_search", "reference": "https://www.moenv.gov.tw/a", "excerpt": "q"}'
        s = Source.model_validate_json(old_json)
        self.assertEqual((s.claim, s.check), (None, None))
        with self.assertRaises(ValidationError):
            Source(source_type="web_search", reference="https://www.moenv.gov.tw/a", check="摘要找不到依據")


class RequiredInfoTests(unittest.TestCase):
    def test_filled_field_without_source_rejected(self):
        with self.assertRaises(ValidationError):
            WasteRequiredInfo(waste_code="D-0299")


class ModuleOutputTests(unittest.TestCase):
    def test_tech_candidate_requires_a_source(self):
        with self.assertRaises(ValidationError):
            TechCandidate(replaced_material="不確定", tech_name="濕法冶金", application="工業級硫酸銅原料", reason="可回收銅", sources=[])

    def test_tech_candidate_requires_an_application(self):
        # 評分器依 application 歸類到用途類別，不可缺漏或空白
        llm = [Source(source_type="llm_inference", reference="m3 辯論")]
        with self.assertRaises(ValidationError):
            TechCandidate(replaced_material="不確定", tech_name="濕法冶金", reason="可回收銅", sources=llm)
        with self.assertRaises(ValidationError):
            TechCandidate(replaced_material="不確定", tech_name="濕法冶金", application="", reason="可回收銅", sources=llm)

    def test_tech_candidate_with_llm_inference_source_allowed(self):
        tc = TechCandidate(replaced_material="不確定", tech_name="濕法冶金",
            application="工業級硫酸銅原料",
            reason="辯論結論",
            sources=[Source(source_type="llm_inference", reference="m3 辯論第 2 輪")],
        )
        self.assertTrue(tc.sources[0].is_llm_inference)


class TechFeasibilityTests(unittest.TestCase):
    """模組 ③ 的成果：逐代碼存放。"""

    def _candidate(self, application="螢石助熔劑替代品"):
        return TechCandidate(replaced_material="不確定", tech_name="乾燥造粒", application=application, reason="含氟化鈣",
                             sources=[Source(source_type="llm_inference", reference="m3 辯論")])

    def test_defaults_to_no_results(self):
        self.assertEqual(TechFeasibilityResult().results, [])

    def test_results_kept_per_code(self):
        result = TechFeasibilityResult(results=[
            CodeTechResult(waste_code="D-0902", process_code="370001", candidates=[self._candidate()]),
            CodeTechResult(waste_code="D-0299", process_code="220001",
                           candidates=[self._candidate("塑膠再生粒"), self._candidate("燃料替代")]),
        ])
        self.assertEqual(len(result.for_code("D-0902")[0].candidates), 1)
        self.assertEqual([c.application for c in result.for_code("D-0299")[0].candidates], ["塑膠再生粒", "燃料替代"])
        self.assertEqual(result.for_code("R-0201"), [])

    def test_same_code_two_processes_kept_apart(self):
        # 結果以「代碼 × 製程」為單位；同一代碼、同一製程底下的不同廢棄物用 description 區分
        result = TechFeasibilityResult(results=[
            CodeTechResult(waste_code="D-0902", process_code="370001", description="氟化鈣污泥",
                           candidates=[self._candidate()]),
            CodeTechResult(waste_code="D-0902", process_code="250022", description="含鋁污泥",
                           candidates=[self._candidate("硫酸鋁原料")]),
        ])
        self.assertEqual([(r.process_code, r.description) for r in result.for_code("D-0902")],
                         [("370001", "氟化鈣污泥"), ("250022", "含鋁污泥")])
        self.assertIsNone(CodeTechResult(waste_code="D-0902").description)

    def test_process_code_must_be_six_digits_or_missing(self):
        self.assertIsNone(CodeTechResult(waste_code="D-0902").process_code)
        with self.assertRaises(ValidationError):
            CodeTechResult(waste_code="D-0902", process_code="70001")

    def test_round_trips_through_json(self):
        result = TechFeasibilityResult(results=[
            CodeTechResult(waste_code="D-0902", process_code="370001", candidates=[self._candidate()]),
        ])
        self.assertEqual(TechFeasibilityResult.model_validate_json(result.model_dump_json()), result)


class OtherModuleOutputTests(unittest.TestCase):
    def test_regulation_finding_fields_round_trip(self):
        from core.contracts import RegulationFinding
        f = RegulationFinding(waste_code="D-0902", tech_name="燒結", product_use="磚", verdict="可能觸法，需人工確認",
                              reasons=["原因一（A法第3條）"], questions=["貴廠是否位於科學園區？"], authority="經濟部",
                              applicable_item="附表編號三十八", procedure="公告再利用", effective="已施行")
        self.assertEqual(RegulationFinding.model_validate_json(f.model_dump_json()), f)
        with self.assertRaises(ValidationError):                      # 至少要有一個原因
            f.model_validate({**f.model_dump(), "reasons": []})
        with self.assertRaises(ValidationError):                      # 待確認問題最多 3 題
            f.model_validate({**f.model_dump(), "questions": ["1", "2", "3", "4"]})

    def test_grounding_status_values(self):
        # 每項的檢查狀態只有 4 個值（子專案 2）
        llm = [Source(source_type="llm_inference", reference="推論")]
        tc = TechCandidate(tech_name="t", application="a", replaced_material="不確定", reason="r", sources=llm,
                           grounding="修正後通過")
        self.assertEqual(tc.grounding, "修正後通過")
        self.assertIsNone(TechCandidate(tech_name="t", application="a", replaced_material="不確定", reason="r",
                                        sources=llm).grounding)
        with self.assertRaises(ValidationError):
            TechCandidate(tech_name="t", application="a", replaced_material="不確定", reason="r", sources=llm,
                          grounding="部分支持")

    def test_grounding_report_counts(self):
        report = GroundingReport(outcome="不通過", summary="s", counts={"通過": 2, "沒有來源支持": 1})
        self.assertEqual(GroundingReport.model_validate_json(report.model_dump_json()).counts["通過"], 2)

    def test_grounding_report_round_trips_through_json(self):
        report = GroundingReport(outcome="不通過", summary="1 項無來源", issues=["m3: 技術 X 只有 LLM 推論"])
        self.assertEqual(GroundingReport.model_validate_json(report.model_dump_json()), report)

    def test_grounding_report_requires_outcome(self):
        # 只有 outcome 一個結果欄位；沒有它（例如只有舊欄位 passed 的資料）就不是合法的報告
        with self.assertRaises(ValidationError):
            GroundingReport.model_validate({"passed": False, "summary": "s"})
        self.assertEqual(GroundingReport(outcome="需人工確認", summary="s").outcome, "需人工確認")


class MergedRequiredInfoTests(unittest.TestCase):
    """開單＋① → ③：必要 2 項＋選填描述 6 項合在 WasteRequiredInfo。"""

    def test_descriptive_fields_are_optional(self):
        self.assertEqual(DESCRIPTIVE_FIELDS, ("description", "process_name", "composition", "current_handling", "properties",
                                              "quantity_note"))
        w = _full_waste()
        self.assertIsNone(w.description)

    def test_filled_descriptive_field_needs_a_source(self):
        with self.assertRaises(ValidationError):
            WasteRequiredInfo(waste_code="D-0902", description="污泥", sources={"waste_code": [USER]})
        w = WasteRequiredInfo(waste_code="D-0902", description="污泥", properties="含水率約 80%",
                              sources={"waste_code": [USER], "description": [USER], "properties": [USER]})
        self.assertEqual((w.description, w.properties), ("污泥", "含水率約 80%"))

    def test_unknown_source_key_rejected(self):
        with self.assertRaises(ValidationError):
            WasteRequiredInfo(waste_code="D-0902", sources={"waste_code": [USER], "color": [USER]})



class M3HandoffTests(unittest.TestCase):
    """③ → ④ 交接格式（docs/建置紀錄/模組3建置.md F1）。"""
    LLM = [Source(source_type="llm_inference", reference="m3 辯論")]

    def _c(self, i=0, material="天然礦物"):
        return TechCandidate(tech_name=f"技術{i}", application=f"用途{i}", replaced_material=material,
                             reason="理由", sources=self.LLM)

    def test_replaced_material_required(self):
        with self.assertRaises(ValidationError):
            TechCandidate(tech_name="t", application="a", reason="r", sources=self.LLM)
        self.assertEqual(self._c(material=UNKNOWN_MATERIAL).replaced_material, "不確定")

    def test_at_most_three_per_code(self):
        self.assertEqual(MAX_TECH_PER_CODE, 3)
        CodeTechResult(waste_code="D-0902", candidates=[self._c(i) for i in range(3)])
        with self.assertRaises(ValidationError):
            CodeTechResult(waste_code="D-0902", candidates=[self._c(i) for i in range(4)])

    def test_web_search_source_needs_url(self):
        src = Source(source_type="web_search", reference="https://www.moenv.gov.tw/report")
        self.assertTrue(src.is_web_search)
        with self.assertRaises(ValidationError):
            Source(source_type="web_search", reference="某個網站")

if __name__ == "__main__":
    unittest.main()
