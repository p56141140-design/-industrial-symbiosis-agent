"""模組 1 需求訪談：依情境挑子項、逐代碼問、在對話中確認、結果寫進必要資訊。
No network calls, no LLM（fake_models）。"""
import unittest

from tests._fakes import auto_answer, drive, fake_models, new_state

from modules.m1_requirement import interview
from modules.m1_requirement.schemas import AgentResult, SubItemAnswer
from orchestrator.graph import build_graph


def _m1(scenario: int, codes: list[str]) -> dict:
    return {"stage": interview.COLLECTING, "scenario": scenario, "codes": codes, "answers": {}, "asks": {}, "reply": ""}


class SlotTests(unittest.TestCase):
    def test_scenario2_asks_only_three(self):
        self.assertEqual(interview.slots(_m1(2, ["D-0299"])),
                         [("composition", "D-0299"), ("stability", "D-0299"), ("hazard", "D-0299")])

    def test_scenario3_asks_reuse_plan(self):
        subs = [s for s, _ in interview.slots(_m1(3, ["D-0299"]))]
        self.assertEqual(subs, ["composition", "stability", "hazard", "planned_tech", "product_use"])

    def test_scenario1_project_items_around_code_items(self):
        subs = [s for s, _ in interview.slots(_m1(1, ["D-0299"]))]
        self.assertEqual(subs[0], "purpose")
        self.assertEqual(subs[-1], "law_concern")

    def test_two_codes_ask_each(self):
        slots = interview.slots(_m1(2, ["D-0299", "R-0201"]))
        self.assertEqual(len(slots), 6)
        self.assertEqual([c for _, c in slots], ["D-0299"] * 3 + ["R-0201"] * 3)

    def test_unknown_answer_saved_as_none(self):
        m1 = _m1(2, ["D-0299"])
        res = AgentResult(answers=[SubItemAnswer(sub_item_id="composition", status="unknown", value="亂寫")])
        interview.apply_answers(m1, res, ("composition", "D-0299"))
        self.assertIsNone(m1["answers"]["D-0299.composition"])
        self.assertIn("待輔導人員確認", interview.summary(m1))


class InterviewFlowTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, scenario, answer_fn=auto_answer, codes=None, skip_first=0):
        with fake_models(scenario=scenario, skip_first=skip_first):
            return await drive(build_graph(), new_state(f"m1-{scenario}-{codes}", codes), answer_fn)

    async def test_finalized_m1_writes_required_info(self):
        path, final, prompts = await self._run(2)
        self.assertEqual(final["m1"]["stage"], "ended")
        w = final["required_info"].wastes[0]
        self.assertEqual(w.quantity_note, "stability 內容")
        self.assertEqual(w.composition, "composition 內容")
        self.assertEqual(w.properties, "是否有害：hazard 內容")
        self.assertEqual(w.process_code, "220001")
        self.assertEqual(w.sources["composition"][0].source_type, "user_provided")
        self.assertIn("以下是這次訪談的整理", prompts[-1]["reply"])
        self.assertEqual(prompts[-1]["stage"], "confirming")

    async def test_scenario3_writes_reuse_plans(self):
        _, final, _ = await self._run(3)
        self.assertEqual(final["reuse_plans"]["D-0299"].planned_tech, "planned_tech 內容")
        self.assertEqual(final["reuse_plans"]["D-0299"].product_use, "product_use 內容")

    async def test_confirm_with_spaces(self):
        answers = lambda p: {"text": " 確認 " if p["stage"] == "confirming" else "x"}  # noqa: E731
        _, final, _ = await self._run(2, answers)
        self.assertEqual(final["m1"]["stage"], "ended")

    async def test_correction_stays_confirming(self):
        seen = {"n": 0}

        def answers(p):
            if p["stage"] != "confirming":
                return {"text": "x"}
            seen["n"] += 1
            return {"text": "每月是 5 噸" if seen["n"] == 1 else "確認"}
        _, final, prompts = await self._run(2, answers)
        confirming = [p for p in prompts if p["stage"] == "confirming"]
        self.assertEqual(len(confirming), 2)     # 修正後再顯示一次彙整，才確認
        self.assertEqual(final["m1"]["stage"], "ended")

    async def test_unanswered_question_given_up_after_max_asks(self):
        # 第 1 題連續兩輪沒答到 → 記成不知道，往下一題
        _, final, prompts = await self._run(2, skip_first=2)
        self.assertIsNone(final["m1"]["answers"]["D-0299.composition"])
        self.assertEqual(final["m1"]["stage"], "ended")
