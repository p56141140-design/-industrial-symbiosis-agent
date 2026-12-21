"""Unit tests for 辯論的提示詞（4C 的 Communication：只傳必要的資訊）。不呼叫 LLM。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m3_debate_prompts
"""
import unittest

from modules.m3_tech_feasibility.prompts import (
    build_critique_prompt, build_manager_prompt, build_propose_prompt, system_prompt,
)
from modules.m3_tech_feasibility.schemas import Critique, Fact, FactSheet, ManagerDecision, ProposedTech, WasteInput
from pydantic import ValidationError

W = WasteInput(waste_code="D-0902", description="測試污泥", process_code="370001", process_name="某製程之廢水處理程序")
SHEET = FactSheet(facts=[Fact(item="成分", content="推想含無機物", inferred=True)], missing=["含水率"])


def _p(app):
    return ProposedTech(tech_name=f"{app}技術", application=app, replaced_material="不確定", reason="理由")


BOARD = {"T1": _p("用途甲"), "C1": _p("用途乙")}
LAST = [("consultant", Critique(target="T1", comment="上一輪的質疑")), ("waste", Critique(target="C1", comment="事實核對"))]


class CommunicationTests(unittest.TestCase):
    def test_propose_sees_facts_but_no_proposals(self):
        text = build_propose_prompt(W, SHEET)
        self.assertIn("推想含無機物", text)
        self.assertIn("無法取得：含水率", text)
        self.assertNotIn("用途乙", text)

    def test_critique_sees_board_and_only_last_round(self):
        text = build_critique_prompt("tech", W, SHEET, BOARD, LAST, round_no=2)
        for word in ("推想含無機物", "T1｜", "C1｜", "用途乙", "上一輪的質疑", "第 1 輪的質疑", "第 2 輪質疑", "你的提案：T1"):
            with self.subTest(word=word):
                self.assertIn(word, text)

    def test_proposers_are_told_to_give_removal_reasons(self):
        for role in ("tech", "consultant"):
            with self.subTest(role=role):
                self.assertIn("刪除的提案列在 removed 並寫理由", build_critique_prompt(role, W, SHEET, BOARD, [], round_no=1))
        self.assertNotIn("removed", build_critique_prompt("waste", W, SHEET, BOARD, [], round_no=1))
        for manual, own in (("tech_agent.md", "T1"), ("consultant.md", "C1")):
            text = system_prompt(manual, role=manual.split("_")[0].removesuffix(".md"))
            with self.subTest(manual=manual):
                self.assertIn("removed", text)
                self.assertIn(f"（例如 {own}）", text)              # based_on 的範例是自己的編號

    def test_first_critique_round_has_no_previous_critiques(self):
        text = build_critique_prompt("waste", W, SHEET, BOARD, [], round_no=1)
        self.assertNotIn("輪的質疑]", text)
        self.assertIn("只核對事實", text)

    def test_manager_sees_facts_board_and_last_critiques(self):
        text = build_manager_prompt(W, SHEET, BOARD, LAST, last_round=3)
        for word in ("推想含無機物", "T1｜", "C1｜", "上一輪的質疑", "第 3 輪的質疑", "只能從"):
            with self.subTest(word=word):
                self.assertIn(word, text)


class ManualTests(unittest.TestCase):
    def test_manuals_exist_with_quota_and_no_gold_words(self):
        for manual, role in (("waste_agent.md", "waste"), ("tech_agent.md", "tech"),
                             ("consultant.md", "consultant"), ("manager.md", None)):
            text = system_prompt(manual, role=role)
            for word in ("螢石", "助熔劑", "CLSM", "控制性低強度", "紅磚", "硫酸鋁", "粗氧化鋅", "氟化鈣"):
                with self.subTest(manual=manual, word=word):
                    self.assertNotIn(word, text)
            self.assertNotIn("{max_searches}", text)
            self.assertNotIn("{max_candidates}", text)
        self.assertIn("最多 2 次", system_prompt("tech_agent.md", role="tech"))
        self.assertIn("最多 2 次", system_prompt("consultant.md", role="consultant"))


    def test_manuals_require_one_claim_one_evidence(self):
        # 子專案 2 的預防做法 2、3：一句一證（引句逐字抄摘要）、先查用途再寫
        searching = (("tech_agent.md", "tech"), ("consultant.md", "consultant"))
        for manual, role in searching:
            text = system_prompt(manual, role=role)
            with self.subTest(manual=manual):
                self.assertIn("evidence", text)
                self.assertIn("逐字", text)
                self.assertNotIn("source_urls", text)
        for manual, role in searching:
            with self.subTest(manual=manual):
                self.assertIn("至少用 1 次搜尋", system_prompt(manual, role=role))


class DecisionTests(unittest.TestCase):
    def test_manager_selects_at_most_three(self):
        ManagerDecision(selected=["T1", "C1", "T2"], reason="r")
        with self.assertRaises(ValidationError):
            ManagerDecision(selected=["T1", "C1", "T2", "C2"], reason="r")


if __name__ == "__main__":
    unittest.main()
