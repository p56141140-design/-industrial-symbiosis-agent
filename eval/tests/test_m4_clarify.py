"""④ 需要釐清時逐題問業者（最多 3 題、只問 1 次），再重新判斷。
整條流程用假回答（fake_models），④ 的法規 agent 與合併問題的 agent 另外換成可控制的假回答。No network calls, no LLM.

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m4_clarify
"""
import asyncio
import json
import unittest

from pydantic_ai.models.function import AgentInfo, FunctionModel

from tests._fakes import _tool, drive, fake_models, new_state
from tests.test_m4_regulation import _state as m4_state

from modules.m4_regulation import node as m4
from modules.m4_regulation.agents import question_agent, regulation_agent
from modules.m4_regulation.config import settings
from orchestrator.graph import build_graph

RECHECK_MARK = "[業者對釐清問題的回答]"


class FakeM4:
    """法規 agent：第一次判斷給 questions，重新判斷（提示詞有 RECHECK_MARK）不再給問題；記下每項第一次嘗試的提示詞。"""

    def __init__(self, questions):
        self.questions = questions
        self.first, self.recheck = [], []

    def __call__(self, messages, info: AgentInfo):
        prompt = messages[0].parts[-1].content
        again = RECHECK_MARK in prompt
        if "[退回" not in prompt:                       # 假回答沒有引用，⑥ 會退回 1 次；只記每項的第一次
            (self.recheck if again else self.first).append(prompt)
        return _tool(info, {"verdict": "可能觸法，需人工確認" if not again else "未見明顯牴觸",
                            "reasons": ["重新判斷" if again else "第一次判斷"], "questions": [] if again else self.questions,
                            "authority": "經濟部", "applicable_item": "未查到", "procedure": "未查到",
                            "effective": "已施行", "cited_refs": []})


def _merge(questions):
    def fn(messages, info: AgentInfo):
        return _tool(info, {"questions": questions})
    return FunctionModel(fn)


def _answers(clarify_answers: list[str]):
    """確認階段回「確認」，釐清問題依序回 clarify_answers，其他回「測試回答」。"""
    queue = list(clarify_answers)

    def fn(prompt: dict) -> dict:
        if prompt.get("phase") == "clarify":
            return {"text": queue.pop(0)}
        return {"text": "確認" if prompt["stage"] == "confirming" else "測試回答"}
    return fn


def _stops(path):
    return [s for i, s in enumerate(path) if i == 0 or s != path[i - 1]]


async def _run(fake: FakeM4, answers: list[str], merged=None):
    with fake_models(scenario=3), regulation_agent.override(model=FunctionModel(fake.__call__)), \
            question_agent.override(model=_merge(merged if merged is not None else fake.questions)):
        path, final, prompts = await drive(build_graph(), new_state("c-1"), _answers(answers))
    return _stops(path), final, [p for p in prompts if p.get("phase") == "clarify"]


class ClarifyFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_questions_skips_asking(self):
        path, final, asked = await _run(FakeM4([]), [])
        self.assertEqual(path[-2:], ["m4", "m6"])
        self.assertEqual(asked, [])
        self.assertNotIn("m4_clarify", final)

    async def test_asks_one_by_one_then_rechecks(self):
        fake = FakeM4(["問題甲？", "問題乙？"])
        path, final, asked = await _run(fake, ["答甲", "答乙"])
        self.assertEqual(path[path.index("m4"):], ["m4", "m4_ask", "m4_recheck", "m6"])
        self.assertEqual([p["reply"] for p in asked],
                         ["法規風險確認需要釐清（第 1／2 題）：問題甲？", "法規風險確認需要釐清（第 2／2 題）：問題乙？"])
        self.assertEqual(len(fake.recheck), 1)
        self.assertIn("問題甲？", fake.recheck[0])
        self.assertIn("答甲", fake.recheck[0])
        self.assertIn("答乙", fake.recheck[0])
        self.assertEqual(final["regulation"].findings[0].reasons, ["重新判斷"])

    async def test_resume_does_not_rerun_agent(self):
        # ④ 問題節點恢復時會從頭重跑到 interrupt；第一次判斷只能跑一次（1 項 → 1 次）
        fake = FakeM4(["問題甲？", "問題乙？"])
        await _run(fake, ["答甲", "答乙"])
        self.assertEqual(len(fake.first), 1)

    async def test_all_unknown_keeps_first_result(self):
        fake = FakeM4(["問題甲？", "問題乙？"])
        _, final, asked = await _run(fake, ["不知道。", " 不清楚 "])
        self.assertEqual(len(asked), 2)
        self.assertEqual(fake.recheck, [])                              # 重新判斷的 agent 一次都不呼叫
        self.assertEqual(final["regulation"].findings[0].reasons, ["第一次判斷"])
        self.assertEqual(final["regulation"].findings[0].grounding, final["m4_clarify"]["first"].findings[0].grounding)

    async def test_recheck_trace_kept_separately(self):
        _, final, _ = await _run(FakeM4(["問題甲？"]), ["答甲"])
        self.assertIn("第一次判斷", json.dumps(final["trace"]["m4"], ensure_ascii=False))
        self.assertIn("重新判斷", json.dumps(final["trace"]["m4_recheck"], ensure_ascii=False))

    async def test_first_pass_errors_dropped_after_recheck(self):
        class FailFirst(FakeM4):
            calls = 0

            def __call__(self, messages, info):
                FailFirst.calls += 1
                if FailFirst.calls == 1:
                    raise RuntimeError("down")                 # 第一次判斷的第一次嘗試失敗，退回後成功並提出問題
                return super().__call__(messages, info)
        _, final, _ = await _run(FailFirst(["問題甲？"]), ["答甲"])
        self.assertTrue(final["m4_clarify"]["errors"])               # 第一次判斷確實有錯誤
        self.assertEqual(final["errors"], [])                        # 重新判斷成功，結尾不再顯示

    async def test_first_pass_errors_kept_when_all_unknown(self):
        class FailFirst(FakeM4):
            def __call__(self, messages, info):
                if self.first:
                    raise RuntimeError("down")
                return super().__call__(messages, info)
        _, final, _ = await _run(FailFirst(["問題甲？"]), ["不知道"])
        self.assertTrue(final["errors"])

    async def test_partial_unknown_still_rechecks(self):
        fake = FakeM4(["問題甲？", "問題乙？"])
        await _run(fake, ["不知道", "是，位於科學園區"])
        self.assertEqual(len(fake.recheck), 1)


class QuestionMergeTests(unittest.TestCase):
    def _node(self, fake, merge_model):
        with regulation_agent.override(model=FunctionModel(fake.__call__)), question_agent.override(model=merge_model):
            return asyncio.run(m4.node(m4_state(1)))

    def test_questions_capped_when_merge_fails(self):
        def boom(messages, info):
            raise RuntimeError("down")
        counter = iter(range(100))

        class Many(FakeM4):
            def __call__(self, messages, info):
                self.questions = [f"問題{next(counter)}？" for _ in range(3)]   # 4 項各 3 題、都不同
                return super().__call__(messages, info)
        out = self._node(Many([]), FunctionModel(boom))
        self.assertEqual(settings.M4_MAX_QUESTIONS, 3)
        self.assertEqual(len(out["m4_clarify"]["questions"]), 3)
        self.assertNotIn("regulation", out)                            # 還沒問完，④ 不算完成

    def test_merge_result_used_and_capped(self):
        out = self._node(FakeM4(["主管機關是誰？", "貴廠位於哪個園區？"]), _merge(["甲？", "乙？", "丙？", "丁？"]))
        self.assertEqual(out["m4_clarify"]["questions"], ["甲？", "乙？", "丙？"])

    def test_single_distinct_question_skips_merge(self):
        def boom(messages, info):
            raise AssertionError("不該呼叫合併")
        out = self._node(FakeM4(["主管機關是誰？"]), FunctionModel(boom))     # 4 項都問同一題
        self.assertEqual(out["m4_clarify"]["questions"], ["主管機關是誰？"])

    def test_too_many_questions_cut_not_failed(self):
        # agent 一項給 5 題：程式截成 3 題，不能讓整項變成「法規檢查失敗」
        out = self._node(FakeM4([f"問題{i}？" for i in range(5)]), _merge(["甲？"]))
        f = out["m4_clarify"]["first"].findings[0]
        self.assertEqual(f.reasons, ["第一次判斷"])
        self.assertEqual(f.questions, ["問題0？", "問題1？", "問題2？"])

    def test_unknown_words(self):
        for text, expected in (("不知道", True), ("不知道。", True), (" 不 清楚 ！", True), ("應該不是，但不確定", False),
                               ("是", False), ("", True)):
            with self.subTest(text=text):
                self.assertEqual(m4.is_unknown(text), expected)


if __name__ == "__main__":
    unittest.main()
