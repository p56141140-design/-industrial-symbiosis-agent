"""Unit tests for 辯論子流程：固定流程、4C（Command、Control、Communication、Coordination）。
所有角色換成假回答（FunctionModel），搜尋換成假的：No network calls, no LLM.

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m3_debate
"""
import re
import unittest
from contextlib import ExitStack

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from modules.m3_tech_feasibility import node as m3
from modules.m3_tech_feasibility.agents import consultant_agent, manager_agent, structured, tech_agent, waste_agent
from modules.m3_tech_feasibility.config import settings
from modules.m3_tech_feasibility.schemas import WasteInput
from tests._fakes import _ev, _json, _out
from tests.test_m3_returns import Fake6
from tools.web_search import SearchHit

W = WasteInput(waste_code="D-0902", description="測試污泥", process_code="370001", process_name="某製程之廢水處理程序")
GOV = "https://www.moenv.gov.tw/r1"


async def fake_search(query):
    return [SearchHit("政府報告", GOV, "這是政府文件的摘要內容"), SearchHit("部落格", "https://blog.example.com/x", "這是政府文件的摘要內容")]


def _prompt(messages):
    return next(p.content for m in messages for p in m.parts if p.part_kind == "user-prompt")


def _searched(messages):
    return any(p.part_kind == "tool-return" for m in messages for p in m.parts)


def _round(prompt):
    m = re.search(r"第 (\d+) 輪質疑", prompt)
    return int(m.group(1)) if m else None


class DebateFakes:
    """各角色的假回答；記下每個角色每次收到的提示詞。"""

    def __init__(self, manager_first=("T1", "Z9"), revise_based_on=None, *, apps=None, return_apps=None,
                 manager_return=("C1", "T1"), cons_searches=0, cons_evidence=False, waste_searches=False):
        self.prompts = {"waste": [], "tech": [], "consultant": [], "manager": []}
        self.manager_first = list(manager_first)
        # 質疑輪重寫提案時不附證據、只填 based_on（模擬模型沒把 evidence 抄回去）；值為 {角色: 編號}
        self.revise_based_on = revise_based_on
        # 各角色提出的用途；提示詞有 [退回 時（⑥ 退回後的辯論）改用 return_apps，manager 改挑 manager_return
        self.apps = apps or {"tech": ["用途甲"], "consultant": ["用途乙"]}
        self.return_apps = return_apps or {"tech": ["新用途甲"], "consultant": ["新用途乙"]}
        self.manager_return = list(manager_return)
        self.cons_searches, self.cons_evidence, self.waste_searches = cons_searches, cons_evidence, waste_searches

    def waste(self, messages, info: AgentInfo):
        prompt = _prompt(messages)
        if self.waste_searches and not _searched(messages):
            return ModelResponse(parts=[ToolCallPart("web_search", {"query": "waste"})])
        self.prompts["waste"].append(prompt)
        n = _round(prompt)
        if n is None:
            return _out(info, {"facts": [{"item": "成分", "content": "推想含無機物", "inferred": True}], "missing": ["含水率"]})
        return _out(info, {"critiques": [{"target": "T1", "comment": f"R{n}-waste"}]})

    def _proposer(self, role, application, n_searches):
        """提出的用途取自 self.apps（提示詞有 [退回 時取自 self.return_apps）；application 只在沒有設定時使用。"""
        def fn(messages, info: AgentInfo):
            prompt = _prompt(messages)
            n = _round(prompt)
            if n is None and n_searches and not _searched(messages):
                return ModelResponse(parts=[ToolCallPart("web_search", {"query": f"{role}{i}"}) for i in range(n_searches)])
            self.prompts[role].append(prompt)
            apps = (self.return_apps if "[退回" in prompt else self.apps).get(role, [application])
            with_ev = role == "tech" or self.cons_evidence
            techs = [{"tech_name": f"{a}技術", "application": a, "replaced_material": "砂", "reason": "理由",
                      "evidence": _ev([GOV, "https://blog.example.com/x"]) if with_ev else []} for a in apps]
            if n is None:
                return _out(info, {"proposals": techs})
            if self.revise_based_on is not None:
                techs = [{**t, "evidence": [], "based_on": self.revise_based_on[role]} for t in techs]
            return _out(info, {"critiques": [{"target": "C1" if role == "tech" else "T1", "comment": f"R{n}-{role}"}],
                          "proposals": techs})
        return fn

    def manager(self, messages, info: AgentInfo):
        prompt = _prompt(messages)
        self.prompts["manager"].append(prompt)
        if "[退回" in prompt:
            return _json({"selected": self.manager_return, "reason": "理由"})
        retried = any(p.part_kind == "retry-prompt" for m in messages for p in m.parts)
        selected = ["T1", "C1"] if retried else self.manager_first
        return _json({"selected": selected, "reason": "理由"})

    def install(self) -> ExitStack:
        stack = ExitStack()
        stack.enter_context(waste_agent.override(model=FunctionModel(self.waste)))
        stack.enter_context(tech_agent.override(model=FunctionModel(self._proposer("tech", "用途甲", 3))))
        stack.enter_context(consultant_agent.override(
            model=FunctionModel(self._proposer("consultant", "用途乙", self.cons_searches))))
        stack.enter_context(manager_agent.override(model=FunctionModel(self.manager)))
        return stack


class DebateTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, fakes):
        with fakes.install():
            return await m3.assess([W], search=fake_search)

    async def test_final_list_comes_from_proposals(self):
        fakes = DebateFakes()
        result, stats, errors, traces = await self._run(fakes)
        self.assertEqual(errors, [])
        cands = result.results[0].candidates
        self.assertEqual([c.application for c in cands], ["用途甲", "用途乙"])
        # Command：manager 選了不存在的 Z9，被要求重選
        self.assertEqual(len(fakes.prompts["manager"]), 2)
        # 來源：tech 的網址只採用通過過濾的；consultant 沒有網址 → LLM 推論
        self.assertEqual([(s.source_type, s.reference) for s in cands[0].sources], [("web_search", GOV)])
        self.assertTrue(cands[1].sources[0].is_llm_inference)
        self.assertIn("模組 3 辯論", cands[1].sources[0].reference)
        self.assertEqual(stats.role_tokens.keys(), {"waste", "tech", "consultant", "manager"})

    async def test_coordination_fixed_rounds(self):
        _, _, _, traces = await self._run(DebateFakes())
        rounds = [(t["round"], t["role"]) for t in traces[0].transcript]
        self.assertEqual(rounds[0], (1, "waste"))
        self.assertEqual(sorted(rounds[1:3]), [(2, "consultant"), (2, "tech")])
        self.assertEqual(settings.M3_DEBATE_ROUNDS, 2)        # 使用者 2026-10-20 由 3 輪改為 2 輪
        critique = [r for r in rounds if 3 <= r[0] <= 4]
        self.assertEqual(len(critique), 6)                     # 2 輪 × 3 個角色
        self.assertEqual(rounds[-1], (5, "manager"))

    async def test_failure_log_names_role_and_round(self):
        # 三個角色同時作答時，要分得出是誰失敗：waste 在第 2 次質疑輪一直交出不合格的格式
        fakes = DebateFakes()
        good_waste = fakes.waste

        def bad_waste(messages, info: AgentInfo):
            if _round(_prompt(messages)) == 2:
                return _out(info, {"critiques": [{"target": "", "comment": "缺編號"}]})
            return good_waste(messages, info)
        fakes.waste = bad_waste
        _, _, errors, traces = await self._run(fakes)
        self.assertEqual(len(errors), 1)                       # 整題失敗
        failures = traces[0].failures
        self.assertEqual([(f["round"], f["role"], f["attempt"]) for f in failures],
                         [(4, "waste", 1), (4, "waste", 2), (4, "waste", 3)])
        self.assertIn("target", failures[0]["error"])          # 看得出是哪個欄位不合格

    async def test_control_search_quotas(self):
        _, stats, _, traces = await self._run(DebateFakes())
        log = traces[0].log
        self.assertEqual(log.count("tech"), 2)                 # 想查 3 次，只分配 2 次
        self.assertEqual(log.count("manager"), 0)
        self.assertEqual(stats.searches, log.count())

    async def test_communication_only_last_round(self):
        fakes = DebateFakes()
        await self._run(fakes)
        propose = fakes.prompts["tech"][0]
        self.assertNotIn("用途乙", propose)                     # 各自提案時看不到 consultant
        second = next(p for p in fakes.prompts["tech"] if _round(p) == 2)
        self.assertIn("R1-consultant", second)                 # 只給上一輪的質疑
        manager = fakes.prompts["manager"][0]
        self.assertIn("R2-waste", manager)
        self.assertNotIn("R1-", manager)                       # 更早的質疑不給

    async def test_manager_keeps_choosing_badly_fails_the_code(self):
        fakes = DebateFakes()
        fakes.manager = lambda messages, info: _json({"selected": ["Z9"], "reason": "理由"})
        result, _, errors, _ = await self._run(fakes)
        self.assertEqual(result.results[0].candidates, [])
        self.assertEqual(len(errors), 1)



    async def test_revised_proposal_keeps_its_evidence(self):
        # 質疑輪重寫時模型沒把 evidence 抄回去，只填 based_on：程式把原提案的證據帶過來
        result, _, errors, _ = await self._run(DebateFakes(revise_based_on={"tech": "T1", "consultant": "C1"}))
        self.assertEqual(errors, [])
        tech = result.results[0].candidates[0]
        self.assertEqual([(s.source_type, s.reference) for s in tech.sources], [("web_search", GOV)])

    async def test_based_on_another_roles_proposal_is_ignored(self):
        # tech_agent 只能沿用自己的提案（T…）；指向 consultant 的 C1 不合併
        result, _, _, _ = await self._run(DebateFakes(revise_based_on={"tech": "C1", "consultant": "T1"}))
        self.assertTrue(result.results[0].candidates[0].sources[0].is_llm_inference)

    async def test_removed_proposals_are_logged_with_reason(self):
        # 刪除提案要寫理由：consultant 第 1 次質疑輪刪掉 C1 並寫理由；tech 沒沿用 T1 也沒寫 → 未說明理由
        fakes = DebateFakes()
        base = fakes._proposer("consultant", "用途乙", 0)

        def cons(messages, info: AgentInfo):
            prompt = _prompt(messages)
            if _round(prompt) == 1:
                fakes.prompts["consultant"].append(prompt)
                new = {"tech_name": "新技術", "application": "用途丙", "replaced_material": "砂", "reason": "理由"}
                return _out(info, {"critiques": [], "proposals": [new],
                                   "removed": [{"id": "C1", "reason": "含氟不適合"}, {"id": "T1", "reason": "不是我的"}]})
            return base(messages, info)
        with fakes.install(), consultant_agent.override(model=FunctionModel(cons)):
            _, _, errors, traces = await m3.assess([W], search=fake_search)
        self.assertEqual(errors, [])
        first = [(r["round"], r["role"], r["id"], r["application"], r["reason"])
                 for r in traces[0].removals if r["round"] == 3]
        self.assertEqual(sorted(first), [(3, "consultant", "C1", "用途乙", "含氟不適合"),
                                         (3, "tech", "T1", "用途甲", "未說明理由")])
        manager = fakes.prompts["manager"][0]
        self.assertNotIn("含氟不適合", manager)                  # 刪除理由不給 manager（Communication 不變）

    async def test_kept_proposals_are_not_removals(self):
        _, _, _, traces = await self._run(DebateFakes(revise_based_on={"tech": "T1", "consultant": "C1"}))
        self.assertEqual(traces[0].removals, [])

    def test_find_removals_only_counts_own_proposals(self):
        from modules.m3_tech_feasibility.debate import find_removals
        from modules.m3_tech_feasibility.schemas import ProposedTech, Removal, RevisedTech
        p = lambda app: ProposedTech(tech_name="t", application=app, replaced_material="砂", reason="r")
        board = {"T1": p("甲"), "C1": p("乙"), "C2": p("丙"), "C3": p("丁")}
        revised = [RevisedTech(**p("乙").model_dump(), based_on="C1"), RevisedTech(**p("戊").model_dump(), based_on="T1"),
                   RevisedTech(**p("丁").model_dump(), based_on="C3")]
        out = find_removals("consultant", revised, [Removal(id="C2", reason="成本太高"), Removal(id="T1", reason="x")], board)
        self.assertEqual(out, [{"id": "C2", "application": "丙", "reason": "成本太高"}])
        out = find_removals("consultant", revised[:1], [], board)
        self.assertEqual([(r["id"], r["reason"]) for r in out], [("C2", "未說明理由"), ("C3", "未說明理由")])


class DebateReturnTests(unittest.IsolatedAsyncioTestCase):
    """⑥ 退回 ③：沿用第一次的事實，重新跑提案 → 質疑 → manager，只補沒通過的項目。"""

    async def _run(self, fakes, fake6):
        p1, p2 = fake6.patches()
        with p1, p2, fakes.install():
            return await m3.assess([W], search=fake_search, grounding=fake6.opts)

    async def test_debate_return_reuses_facts(self):
        fakes = DebateFakes(cons_searches=1, cons_evidence=True)
        result, _, errors, traces = await self._run(fakes, Fake6(fail={"用途乙"}))
        self.assertEqual(errors, [])
        trace = traces[0]
        ret = [(t["round"], t["role"]) for t in trace.transcript if t.get("phase") == "return"]
        self.assertNotIn((1, "waste"), ret)                     # 不再整理事實
        self.assertEqual(sorted(ret[:2]), [(2, "consultant"), (2, "tech")])
        self.assertEqual(len([r for r in ret if 3 <= r[0] <= 2 + settings.M3_DEBATE_ROUNDS]),
                         3 * settings.M3_DEBATE_ROUNDS)
        self.assertEqual([r for r in ret if r[1] == "manager"], [(settings.M3_DEBATE_ROUNDS + 3, "manager")])
        self.assertEqual(len([p for p in fakes.prompts["waste"] if _round(p) is None]), 1)
        # 退回的提案輪拿到第一次的事實與退回段落
        propose = next(p for p in fakes.prompts["tech"] if "[退回" in p and _round(p) is None)
        self.assertIn("推想含無機物", propose)
        self.assertIn("[已保留的項目（不能再提）]", propose)
        self.assertIn("[退回", fakes.prompts["manager"][-1])
        self.assertTrue(any("[退回" in p and _round(p) == 1 for p in fakes.prompts["consultant"]))
        self.assertFalse(any("[退回" in p for p in fakes.prompts["waste"]))   # 只核對事實，不給退回段落
        cands = result.results[0].candidates
        self.assertEqual([c.application for c in cands], ["用途甲", "新用途乙"])
        self.assertEqual(cands[1].grounding, "通過")

    async def test_debate_return_quotas(self):
        fakes = DebateFakes(cons_searches=3, cons_evidence=True, waste_searches=True)
        _, _, errors, traces = await self._run(fakes, Fake6(fail={"用途乙"}))
        self.assertEqual(errors, [])
        records = traces[0].log.records
        count = lambda role, phase: len([r for r in records if r.role == role and r.phase == phase])
        self.assertEqual((count("tech", "main"), count("consultant", "main"), count("waste", "main")), (2, 2, 2))
        self.assertEqual((count("tech", "return"), count("consultant", "return"), count("waste", "return")), (2, 2, 0))
        self.assertEqual(count("manager", "return"), 0)

    async def test_debate_return_prompts_use_return_limits(self):
        # 退回時：waste_agent 的系統提示詞寫退回的搜尋額度（0 次）；manager 的任務上限是被退回的項數，不再出現每代碼上限
        fakes = DebateFakes(cons_searches=1, cons_evidence=True)
        systems, waste = [], fakes.waste

        def recording_waste(messages, info: AgentInfo):
            systems.append("".join(p.content for m in messages for p in m.parts if p.part_kind == "system-prompt"))
            return waste(messages, info)
        fakes.waste = recording_waste
        _, _, errors, _ = await self._run(fakes, Fake6(fail={"用途乙"}))
        self.assertEqual(errors, [])
        first, ret = systems[:1 + settings.M3_DEBATE_ROUNDS], systems[1 + settings.M3_DEBATE_ROUNDS:]
        self.assertEqual(len(ret), settings.M3_DEBATE_ROUNDS)
        self.assertTrue(all("最多 2 次" in s for s in first))
        self.assertTrue(all("最多 0 次" in s and "最多 2 次" not in s for s in ret))
        manager_return = fakes.prompts["manager"][-1]
        self.assertIn("[退回", manager_return)
        self.assertIn("挑選，最多 1 項", manager_return)
        self.assertNotIn(f"最多 {settings.M3_MAX_CANDIDATES} 項", manager_return)
        self.assertIn(f"挑選，最多 {settings.M3_MAX_CANDIDATES} 項", fakes.prompts["manager"][0])

    async def test_debate_return_keeps_passed_items(self):
        fakes = DebateFakes(manager_first=("T1", "C1", "T2"), cons_searches=1, cons_evidence=True,
                            apps={"tech": ["用途甲", "用途丙"], "consultant": ["用途乙"]})
        result, _, errors, traces = await self._run(fakes, Fake6(fail={"用途丙"}))
        self.assertEqual(errors, [])
        cands = result.results[0].candidates
        self.assertEqual([c.application for c in cands], ["用途甲", "用途乙", "新用途乙"])
        self.assertEqual([c.grounding for c in cands[:2]], ["通過", "通過"])   # 通過的兩項原樣保留

    async def test_debate_return_manager_limited_to_slots(self):
        fakes = DebateFakes(cons_searches=1, cons_evidence=True, manager_return=("T2", "C1", "T1"),
                            return_apps={"tech": ["新用途甲", "新用途丙"], "consultant": ["新用途乙"]})
        fake6 = Fake6(fail={"用途乙"})
        result, _, errors, traces = await self._run(fakes, fake6)
        self.assertEqual(errors, [])
        self.assertEqual([c.application for c in result.results[0].candidates], ["用途甲", "新用途丙"])
        self.assertEqual(traces[0].returns["new_apps"], ["新用途丙"])
        self.assertNotIn("新用途乙", fake6.judged)               # 超過位置的不交 ⑥

    async def test_debate_return_banned_pick_does_not_take_slot(self):
        # manager 第一個挑的用途和已保留的項目相同（禁用）→ 程式丟掉、不佔位置，由第二個挑的補上
        fakes = DebateFakes(cons_searches=1, cons_evidence=True, manager_return=("T1", "C1"),
                            return_apps={"tech": ["用途甲"], "consultant": ["新用途乙"]})
        fake6 = Fake6(fail={"用途乙"})
        result, _, errors, traces = await self._run(fakes, fake6)
        self.assertEqual(errors, [])
        self.assertEqual([c.application for c in result.results[0].candidates], ["用途甲", "新用途乙"])
        self.assertEqual(traces[0].returns["dropped"], ["用途甲"])
        self.assertEqual(traces[0].returns["new_apps"], ["新用途乙"])


class OutputModeTests(unittest.TestCase):
    def test_claude_uses_prompted_output_others_use_tool_output(self):
        from pydantic_ai import PromptedOutput
        from modules.m3_tech_feasibility.schemas import FactSheet
        self.assertIsInstance(structured("anthropic:claude-opus-5-5", FactSheet), PromptedOutput)
        # Claude 經 OpenRouter 也一樣（同一個模型，同樣不接受強制工具呼叫）
        self.assertIsInstance(structured("openrouter:anthropic/claude-opus-5.5", FactSheet), PromptedOutput)
        from modules.m3_tech_feasibility.agents import output_for
        self.assertIsInstance(output_for("waste", FactSheet), PromptedOutput)   # waste 改用 Claude（2026-10-20）
        for spec in ("openai:gpt-5.6-luna", "openrouter:openai/gpt-6.1-sol", "openrouter:google/gemini-3.8-flash",
                     "google:gemini-3.8-flash"):
            with self.subTest(spec=spec):
                self.assertIs(structured(spec, FactSheet), FactSheet)

if __name__ == "__main__":
    unittest.main()
