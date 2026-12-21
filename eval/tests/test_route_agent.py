"""route agent：LLM 判斷情境，失敗時走情境 1。No network calls（假模型）。"""
import unittest

from pydantic_ai.models.function import FunctionModel
from tests._fakes import make_fake_extract, make_fake_route, new_state

from modules.m1_requirement.agents import extraction_agent
from orchestrator.graph import route
from orchestrator.route_agent import decide_scenario, route_agent


def _boom(messages, info):
    raise RuntimeError("模型掛了")


class RouteAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_route_agent_picks_scenario(self):
        with route_agent.override(model=FunctionModel(make_fake_route(3))):
            d = await decide_scenario("這樣做會不會違規？")
        self.assertEqual(d.scenario, 3)

    async def test_route_agent_failure_falls_back_to_scenario_1(self):
        with route_agent.override(model=FunctionModel(_boom)):
            d = await decide_scenario("隨便")
        self.assertEqual(d.scenario, 1)

    async def test_route_node_writes_plan(self):
        with route_agent.override(model=FunctionModel(make_fake_route(2))), \
                extraction_agent.override(model=FunctionModel(make_fake_extract())):
            update = await route(new_state(question="找技術"))
        self.assertEqual(update["module_plan"], ["m1", "m3", "m4", "m6"])
        self.assertEqual(update["scenario"], 2)
        self.assertTrue(update["route_reason"])
        self.assertEqual((update["m1"]["scenario"], update["m1"]["stage"]), (2, "collecting"))   # ① 的訪談已準備好
