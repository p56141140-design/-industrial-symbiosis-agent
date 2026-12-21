"""④ 釐清最多 M4_CLARIFY_ROUNDS 輪：重新判斷後還有沒問過的問題就再問一輪；問過的不重問；
某一輪全部回答不知道就保留上一次的結果。整條流程用假回答（fake_models）。No network calls, no LLM.

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m4_rounds
"""
import unittest
from unittest.mock import patch

from pydantic_ai.models.function import AgentInfo, FunctionModel

from tests._fakes import _tool, drive, fake_models, new_state
from tests.test_m4_clarify import RECHECK_MARK, _answers, _stops

from modules.m4_regulation.agents import question_agent, regulation_agent
from modules.m4_regulation.config import settings
from orchestrator.graph import build_graph


class Staged:
    """第一次判斷給 first_q；第 1 輪重新判斷（提示詞還沒有 round1_q 的回答）給 round1_q；第 2 輪給 round2_q。
    reasons 標出是哪一次判斷；記下每次（第一次嘗試）的提示詞。"""

    def __init__(self, first_q, round1_q, round2_q=()):
        self.first_q, self.round1_q, self.round2_q = list(first_q), list(round1_q), list(round2_q)
        self.prompts = {0: [], 1: [], 2: []}

    def stage(self, prompt: str) -> int:
        if RECHECK_MARK not in prompt:
            return 0
        new = [q for q in self.round1_q if q not in self.first_q]
        return 2 if new and any(f"問：{q}" in prompt for q in new) else 1

    def __call__(self, messages, info: AgentInfo):
        prompt = messages[0].parts[-1].content
        k = self.stage(prompt)
        if "[退回" not in prompt:
            self.prompts[k].append(prompt)
        questions = (self.first_q, self.round1_q, self.round2_q)[k]
        return _tool(info, {"verdict": "可能觸法，需人工確認", "reasons": [("第一次判斷", "第1輪重新判斷", "第2輪重新判斷")[k]],
                            "questions": questions, "authority": "經濟部", "applicable_item": "未查到",
                            "procedure": "未查到", "effective": "已施行", "cited_refs": []})


def _echo_merge(messages, info: AgentInfo):
    """假的合併 agent：原樣交回各項提出的問題（不處理改寫）。"""
    prompt = messages[0].parts[-1].content
    listed = prompt.split("[各項提出的問題]\n")[1].split("\n\n")[0]
    return _tool(info, {"questions": [l[2:] for l in listed.splitlines()]})


def _fixed_merge(round1_out, round2_out):
    """第 1 輪（提示詞沒有「已問過」）回 round1_out，之後回 round2_out。"""
    def fn(messages, info: AgentInfo):
        prompt = messages[0].parts[-1].content
        return _tool(info, {"questions": round2_out if "[前幾輪已問過" in prompt else round1_out})
    return fn


async def _run(fake: Staged, answers: list[str], merge=_echo_merge):
    with fake_models(scenario=3), regulation_agent.override(model=FunctionModel(fake.__call__)), \
            question_agent.override(model=FunctionModel(merge)):
        path, final, prompts = await drive(build_graph(), new_state("r-1"), _answers(answers))
    return _stops(path), final, [p["reply"] for p in prompts if p.get("phase") == "clarify"]


class RoundTests(unittest.IsolatedAsyncioTestCase):
    async def test_second_round_asks_only_new_questions(self):
        fake = Staged(["甲？"], ["甲？", "乙？"])
        path, final, asked = await _run(fake, ["答甲", "答乙"])
        self.assertEqual(path[path.index("m4"):], ["m4", "m4_ask", "m4_recheck", "m4_ask", "m4_recheck", "m6"])
        self.assertEqual(asked, ["法規風險確認需要釐清（第 1／1 題）：甲？",
                                 "法規風險確認還需要釐清（第 2 輪，第 1／1 題）：乙？"])     # 甲 問過，不重問
        self.assertEqual(final["regulation"].findings[0].reasons, ["第2輪重新判斷"])
        self.assertIn("答甲", fake.prompts[2][0])                       # 第 2 輪重新判斷帶入所有輪的問與答
        self.assertIn("答乙", fake.prompts[2][0])
        self.assertEqual([h["questions"] for h in final["m4_clarify"]["history"]], [["甲？"], ["乙？"]])
        self.assertEqual([h["answers"] for h in final["m4_clarify"]["history"]], [["答甲"], ["答乙"]])
        self.assertEqual(set(final["trace"]), {"m4", "m4_recheck", "m4_recheck2"})

    async def test_reworded_asked_question_not_reasked(self):
        # 業者答不知道的題目，重新判斷時換句話留在 questions；只剩 1 題也要交給合併 agent 判斷是否問過
        fake = Staged(["貴廠是否位於科學園區內？", "污泥成分？"], ["貴廠是否位於科學園區？"])
        path, final, asked = await _run(fake, ["不知道", "氟化鈣"], merge=_fixed_merge(
            ["貴廠是否位於科學園區內？", "污泥成分？"], []))
        self.assertEqual(len(asked), 2)                                  # 沒有第 2 輪
        self.assertEqual(path[-2:], ["m4_recheck", "m6"])

    async def test_merge_copying_asked_question_is_filtered(self):
        fake = Staged(["甲？"], ["甲？", "乙？", "丙？"])
        _, final, asked = await _run(fake, ["答甲", "答乙"], merge=_fixed_merge(["甲？"], ["甲？", "乙？"]))
        self.assertEqual(asked[1], "法規風險確認還需要釐清（第 2 輪，第 1／1 題）：乙？")   # 甲 被過濾

    async def test_round1_empty_merge_keeps_questions(self):
        # 第 1 輪沒有問過的題目，合併 agent 回空清單時不能把問題全丟掉
        fake = Staged(["甲？", "乙？"], [])
        _, _, asked = await _run(fake, ["答甲", "答乙"], merge=_fixed_merge([], []))
        self.assertEqual(len(asked), 2)

    async def test_round2_all_unknown_keeps_round1_result(self):
        fake = Staged(["甲？"], ["乙？"])
        _, final, asked = await _run(fake, ["答甲", "不知道"])
        self.assertEqual(len(asked), 2)
        self.assertEqual(fake.prompts[2], [])                           # 第 2 輪不重新判斷
        self.assertEqual(final["regulation"].findings[0].reasons, ["第1輪重新判斷"])

    async def test_no_new_questions_after_round1_ends(self):
        fake = Staged(["甲？"], ["甲？"])
        path, final, asked = await _run(fake, ["答甲"])
        self.assertEqual(len(asked), 1)
        self.assertEqual(path[-2:], ["m4_recheck", "m6"])
        self.assertEqual(final["regulation"].findings[0].reasons, ["第1輪重新判斷"])

    async def test_round_limit(self):
        fake = Staged(["甲？"], ["乙？"], ["丙？"])
        _, final, asked = await _run(fake, ["答甲", "答乙"])
        self.assertEqual(settings.M4_CLARIFY_ROUNDS, 2)
        self.assertEqual(len(asked), 2)                                  # 丙 是第 2 輪之後的問題，不再問
        self.assertEqual(final["regulation"].findings[0].reasons, ["第2輪重新判斷"])
        with patch.object(settings, "M4_CLARIFY_ROUNDS", 1):
            _, final, asked = await _run(Staged(["甲？"], ["乙？"]), ["答甲"])
        self.assertEqual(len(asked), 1)
        self.assertEqual(final["regulation"].findings[0].reasons, ["第1輪重新判斷"])


class OldCheckpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_old_clarify_without_keep_all_unknown(self):
        # 改成多輪之前存的工單：m4_clarify 只有 questions／answers／first，停在 m4_ask；恢復後全部回答不知道
        from core.contracts import RegulationCheckResult
        from modules.m4_regulation import node as m4
        first = RegulationCheckResult(findings=[])
        state = {"m4_clarify": {"questions": ["甲？"], "answers": ["不知道"], "first": first}, "errors": []}
        update = await m4.recheck_node(state)
        self.assertIs(update["regulation"], first)


if __name__ == "__main__":
    unittest.main()
