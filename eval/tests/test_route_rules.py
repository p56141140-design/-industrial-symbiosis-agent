"""route_rules.py：情境 → 模組清單（停靠表）。No network calls, no LLM."""
import unittest

import tests  # noqa: F401  (puts backend/ on sys.path)

from orchestrator.route_rules import ROAD, SCENARIO_MODULES, plan_modules


class PlanModulesTests(unittest.TestCase):
    def test_scenario_table(self):
        self.assertEqual(plan_modules(1), ["m1", "m3", "m4", "m6"])
        self.assertEqual(plan_modules(2), ["m1", "m3", "m4", "m6"])
        self.assertEqual(plan_modules(3), ["m1", "m4", "m6"])

    def test_plan_follows_road_order(self):
        for scenario in SCENARIO_MODULES:
            plan = plan_modules(scenario)
            self.assertEqual(plan, sorted(plan, key=ROAD.index))

    def test_unknown_scenario_rejected(self):
        with self.assertRaises(ValueError):
            plan_modules(4)
