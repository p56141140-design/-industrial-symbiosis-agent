"""① 同一子項有新回答時：由擷取 agent 寫出完整、最新的內容（補充＝已記內容＋新內容；矛盾＝只寫新的），
程式直接取代（modules/m1_requirement/interview.apply_answers、sop/extract.md）。No network calls, no LLM.

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m1_merge
"""
import unittest

from tests._fakes import new_state

from modules.m1_requirement import interview
from modules.m1_requirement import node as m1
from modules.m1_requirement.agents import extraction_agent
from modules.m1_requirement.schemas import AgentResult

CODE = "D-0299"
KEY = interview.slot_key("composition", CODE)


def _result(value: str) -> AgentResult:
    return AgentResult.model_validate({"answers": [
        {"sub_item_id": "composition", "status": "answered", "value": value, "waste_code": CODE}]})


class LatestValueTests(unittest.TestCase):
    def setUp(self):
        self.m1 = m1.new_m1({**new_state(), "scenario": 1})

    def test_agent_value_replaces_in_collecting(self):
        # 程式不自己合併：agent 交出的就是完整、最新的內容
        interview.apply_answers(self.m1, _result("氟化鈣污泥"), None)
        interview.apply_answers(self.m1, _result("氟化鈣污泥，含水率約 40%"), None)
        self.assertEqual(self.m1["answers"][KEY], "氟化鈣污泥，含水率約 40%")
        interview.apply_answers(self.m1, _result("污泥餅"), None)              # 矛盾：用最新的
        self.assertEqual(self.m1["answers"][KEY], "污泥餅")

    def test_prompt_shows_answer_on_file(self):
        # agent 要看得到已記的內容，才能把新細節接上去
        interview.apply_answers(self.m1, _result("氟化鈣污泥"), None)
        prompt = interview._extraction_prompt(self.m1, "含水率約 40%", None)
        self.assertIn(f"- {KEY}: 氟化鈣污泥", prompt)

    def test_sop_has_supplement_and_correction_examples(self):
        sop = "\n".join(p for p in extraction_agent._system_prompts)
        self.assertIn("氟化鈣污泥，含水率約 40%", sop)                         # 這次實測的案例（補充）
        self.assertIn("每月約 30 公噸", sop)                                  # 矛盾的例子（用最新的）


if __name__ == "__main__":
    unittest.main()
