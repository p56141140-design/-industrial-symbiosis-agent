"""Unit tests for ① 先擷取第一句話已回答的子項（modules/m1_requirement/interview.prefill、node.start_m1）。
擷取 agent 換成假回答（FunctionModel）：No network calls, no LLM.

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m1_prefill
"""
import asyncio
import unittest

from pydantic_ai.models.function import AgentInfo, FunctionModel

from tests._fakes import _tool, new_state

from modules.m1_requirement import interview
from modules.m1_requirement import node as m1
from modules.m1_requirement.agents import extraction_agent
from modules.m1_requirement.field_schema import SCENARIO_SUB_ITEMS, SUB_ITEMS

CODE = "D-0299"


def _extract(answers: dict[str, str], seen: list[str] | None = None):
    """假擷取：回答 answers 裡的子項（逐代碼的標 CODE）。"""
    def fn(messages, info: AgentInfo):
        if seen is not None:
            seen.append(messages[-1].parts[-1].content)
        return _tool(info, {"answers": [
            {"sub_item_id": k, "status": "answered", "value": v,
             "waste_code": CODE if SUB_ITEMS[k]["per_code"] else None} for k, v in answers.items()]})
    return FunctionModel(fn)


def _start(scenario: int, model, question="想把污泥燒結做成磚") -> dict:
    with extraction_agent.override(model=model):
        return asyncio.run(m1.start_m1(new_state(question=question, codes=[CODE]), scenario))


class PrefillTests(unittest.TestCase):
    def test_prefill_skips_answered_slot(self):
        seen: list[str] = []
        state = _start(3, _extract({"planned_tech": "燒結"}, seen))
        self.assertEqual(state["answers"], {f"{CODE}.planned_tech": "燒結"})
        self.assertIn("想把污泥燒結做成磚", seen[0])            # 擷取看的是第一句話
        self.assertNotIn("[剛問的子項]", seen[0])               # 還沒問任何一題
        self.assertEqual(state["stage"], "collecting")
        self.assertIn(m1.INTRO, state["reply"])
        self.assertIn(interview.question(interview.next_slot(state)), state["reply"])
        self.assertNotIn("什麼技術", state["reply"])

    def test_prefill_all_goes_to_confirming(self):
        everything = {i: f"{i} 內容" for i in SCENARIO_SUB_ITEMS[2]}
        state = _start(2, _extract(everything))
        self.assertEqual(state["stage"], "confirming")
        self.assertTrue(state["reply"].startswith("以下是這次訪談的整理"))

    def test_prefill_failure_starts_normally(self):
        def boom(messages, info):
            raise RuntimeError("down")
        state = _start(1, FunctionModel(boom))
        self.assertEqual(state["answers"], {})
        self.assertEqual(state["stage"], "collecting")
        self.assertIn(interview.question(interview.next_slot(state)), state["reply"])

    def test_unknown_in_first_sentence_is_not_recorded(self):
        # 第一句話不會回答「不知道」；擷取誤標 unknown 時不記，之後照樣會問到
        def fn(messages, info):
            return _tool(info, {"answers": [{"sub_item_id": "hazard", "status": "unknown", "waste_code": CODE}]})
        state = _start(2, FunctionModel(fn))
        self.assertEqual(state["answers"], {})


if __name__ == "__main__":
    unittest.main()
