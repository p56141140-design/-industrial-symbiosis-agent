"""state.py：新工單的基本資料與必要資訊起點。No network calls, no LLM."""
import unittest

from tests._fakes import INDUSTRY, PROCESS, new_state

from core.contracts import RequiredInfo
from orchestrator.state import PipelineState


class NewPipelineStateTests(unittest.TestCase):
    def setUp(self):
        self.state = new_state(codes=["D-0299", "R-0201"])

    def test_basic_fields_filled(self):
        self.assertEqual(self.state["selected_codes"], ["D-0299", "R-0201"])
        self.assertEqual((self.state["industry_code"], self.state["process_code"]), (INDUSTRY, PROCESS))
        self.assertEqual(self.state["status"], "running")
        self.assertNotIn("scenario", self.state)   # 由 route 站填入

    def test_required_info_starts_from_selection(self):
        info = self.state["required_info"]
        self.assertIsInstance(info, RequiredInfo)
        self.assertEqual([(w.waste_code, w.process_code) for w in info.wastes],
                         [("D-0299", PROCESS), ("R-0201", PROCESS)])
        self.assertEqual(info.wastes[0].sources["waste_code"][0].source_type, "user_provided")

    def test_user_role_defaults_to_factory(self):
        self.assertEqual(self.state["user_role"], "factory")
        self.assertEqual(new_state(user_role="reuse_org")["user_role"], "reuse_org")

    def test_only_declared_keys_used(self):
        self.assertLessEqual(set(self.state), set(PipelineState.__annotations__))

