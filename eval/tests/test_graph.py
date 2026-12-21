"""graph.py：三種情境停靠的站與順序正確，能從頭跑到尾。No network calls, no LLM（fake_models）。"""
import unittest
import warnings

from tests._fakes import auto_answer, drive, fake_models, new_state

from orchestrator.graph import build_graph


def _stops(path: list[str]) -> list[str]:
    """把連續重複的站合併（① 每回答一輪就經過一次）。"""
    return [s for i, s in enumerate(path) if i == 0 or s != path[i - 1]]


async def _run(scenario: int, codes=None):
    with warnings.catch_warnings(record=True) as caught, fake_models(scenario=scenario):
        warnings.simplefilter("always")
        path, final, prompts = await drive(build_graph(), new_state(f"g-{scenario}", codes), auto_answer)
    return _stops(path), final, prompts, caught


class GraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_scenario_2_stops(self):
        path, final, _, _ = await _run(2)
        self.assertEqual(path, ["route", "m1", "m3", "m4", "m6"])
        self.assertEqual(final["status"], "completed")

    async def test_scenario_3_skips_m3(self):
        path, final, _, _ = await _run(3)
        self.assertEqual(path, ["route", "m1", "m4", "m6"])
        self.assertNotIn("tech_feasibility", final)

    async def test_m3_evaluates_each_selected_code(self):
        _, final, _, _ = await _run(1, ["D-0299", "R-0201"])
        self.assertEqual([r.waste_code for r in final["tech_feasibility"].results], ["D-0299", "R-0201"])

    async def test_checkpoint_restores_contract_types_without_warnings(self):
        *_, caught = await _run(2)
        self.assertEqual([str(w.message) for w in caught if "unregistered type" in str(w.message)], [])
