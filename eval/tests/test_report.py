"""orchestrator/report.py：⑥ 之後的總結報告（訪談整理、法規釐清問答、可行技術、法規風險），markdown 與 PDF。
整條流程用假回答（fake_models）跑出工單再產生報告。No network calls, no LLM.

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_report
"""
import unittest

from pydantic_ai.models.function import FunctionModel

from tests._fakes import drive, fake_models, new_state
from tests.test_m4_clarify import FakeM4, _answers, _merge

from modules.m4_regulation.agents import question_agent, regulation_agent
from orchestrator import report
from orchestrator.graph import build_graph

TITLES = ["基本資料", "一、訪談整理", "二、法規釐清問答", "三、可行的再利用技術", "四、法規風險"]


async def _final(scenario: int, questions=("貴廠位於哪個園區？",), answers=("新竹科學園區",)) -> dict:
    fake = FakeM4(list(questions))
    with fake_models(scenario=scenario), regulation_agent.override(model=FunctionModel(fake.__call__)), \
            question_agent.override(model=_merge(list(questions))):
        _, final, _ = await drive(build_graph(), new_state(f"rep-{scenario}"), _answers(list(answers)))
    # 假回答沒有引用法規原文，⑥ 會判不通過；報告只列通過的項目，這裡改成通過來檢查內容
    reg = final["regulation"]
    final["regulation"] = reg.model_copy(update={"findings": [f.model_copy(update={"grounding": "通過"}) for f in reg.findings]})
    return final


def _text(sections) -> str:
    return report.to_markdown(sections)


class ReportContentTests(unittest.IsolatedAsyncioTestCase):
    async def test_sections_in_order(self):
        sections = report.build_report(await _final(1))
        self.assertEqual([s.title for s in sections], TITLES)

    async def test_interview_and_clarify_qa(self):
        md = _text(report.build_report(await _final(1)))
        self.assertIn("成分與物理狀態", md)
        self.assertIn("貴廠位於哪個園區？", md)
        self.assertIn("新竹科學園區", md)

    async def test_regulation_has_conclusion_reasons_and_details_only(self):
        final = await _final(1)
        md = _text(report.build_report(final))
        f = final["regulation"].findings[0]
        self.assertIn(f"結論：{f.verdict}", md)
        self.assertIn("重新判斷", md)                                    # 原因
        self.assertIn("主管機關：經濟部", md)                             # 補充說明
        self.assertNotIn("需要確認的問題", md)                            # 問答另有一段
        self.assertNotIn("來源判斷", md)

    async def test_only_grounded_items_listed(self):
        final = await _final(1)
        tf = final["tech_feasibility"]
        cands = tf.results[0].candidates
        cands[0] = cands[0].model_copy(update={"grounding": "沒有來源支持"})
        md = _text(report.build_report(final))
        self.assertNotIn(cands[0].tech_name, md.split("四、法規風險")[0].split("三、可行的再利用技術")[1])
        self.assertIn("省略 1 項", md)

    async def test_scenario3_lists_planned_tech(self):
        final = await _final(3)
        plan = next(iter(final["reuse_plans"].values()))
        sections = report.build_report(final)
        self.assertEqual(sections[3].title, "三、評估中的再利用技術")     # 情境 3 是使用者自己的技術，沒經過 ③ 與 ⑥
        tech_part = _text(sections).split("三、評估中的再利用技術")[1].split("四、法規風險")[0]
        self.assertIn(plan.planned_tech, tech_part)

    async def test_no_clarify_says_none(self):
        md = _text(report.build_report(await _final(1, questions=(), answers=())))
        self.assertIn("這次沒有需要向業者釐清的問題", md)

    async def test_old_run_without_history(self):
        # 改成多輪之前存的工單：m4_clarify 只有一輪的 questions／answers，沒有 history
        final = await _final(1)
        final["m4_clarify"] = {"questions": ["舊題目？"], "answers": ["舊回答"], "first": final["regulation"]}
        md = _text(report.build_report(final))
        self.assertIn("舊題目？", md)
        self.assertIn("回應：舊回答", md)

    async def test_date_is_finish_date(self):
        md = _text(report.build_report(await _final(1), finished="2026-12-01T09:30:00+00:00"))
        self.assertIn("完成日期：2026-12-01", md)

    async def test_pdf_bytes(self):
        pdf = report.to_pdf(report.build_report(await _final(1)))
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertGreater(len(pdf), 1000)

    async def test_pdf_font_index_from_settings(self):
        # Linux 主機的 Noto CJK 是 .ttc，繁體中文不是第一個字型：取第幾個由 REPORT_FONT_INDEX 決定
        from unittest.mock import patch
        from fpdf import FPDF
        from core.config import settings
        sections = report.build_report(await _final(1))
        with patch.object(settings, "REPORT_FONT_INDEX", 1), \
                patch.object(FPDF, "add_font", autospec=True, side_effect=FPDF.add_font) as add_font:
            report.to_pdf(sections)
        self.assertEqual(add_font.call_args.kwargs["collection_font_number"], 1)


if __name__ == "__main__":
    unittest.main()
