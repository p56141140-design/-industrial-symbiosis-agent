"""④ 輸出的長度規則：原因最多 3 點、字數不算括號、超過就退回重寫（最多 2 次，最後一次照收）。
agent 換成假回答（FunctionModel），不呼叫真的 LLM。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m4_length
"""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from tests.test_m4_regulation import ANSWER, REF, _state, _wiki

from modules.m4_regulation import node as m4
from modules.m4_regulation.agents import question_agent, regulation_agent
from modules.m4_regulation.config import settings
from modules.m4_regulation.schemas import reason_limit, visible_len

LONG = "很" * 50
SHORT_DETAIL = "產源在一般工業區，主管機關是經濟部（經濟部再利用辦法第2條）"


def _answer(**change) -> dict:
    return {**ANSWER, "authority": SHORT_DETAIL, "cited_refs": [REF], **change}


class Scripted:
    """先讀原文，之後依序交出 outputs 裡的答案；收到退回（RetryPromptPart）就交下一個。記下退回訊息。"""

    def __init__(self, *outputs: dict):
        self.outputs, self.sent, self.retries = list(outputs), 0, []

    def __call__(self, messages, info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        self.retries += [p.content for p in last.parts if isinstance(p, RetryPromptPart)]
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("read_raw", {"ref": REF})])
        out = self.outputs[min(self.sent, len(self.outputs) - 1)]
        self.sent += 1
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, out)])


class VisibleLenTests(unittest.TestCase):
    def test_parentheses_not_counted(self):
        self.assertEqual(visible_len("主管機關是經濟部（經濟部再利用辦法第2條）"), 8)
        self.assertEqual(visible_len("用途限水泥原料 (附表編號三十八)"), 7)
        self.assertEqual(visible_len("  "), 0)
        self.assertEqual(visible_len("甲（A法（附表）第3條）乙"), 2)          # 括號裡還有括號
        self.assertEqual(visible_len("甲(A法第3條）乙"), 2)                   # 全形半形混用
        self.assertEqual(visible_len("甲（這裡是很長的說明）乙"), 12)          # 括號裡不是法條：括號與內容都照算
        self.assertEqual(visible_len("甲(A法）乙"), 6)
        self.assertEqual(visible_len("甲（未閉合乙"), 6)                      # 沒有閉合的括號照算
        self.assertEqual(reason_limit("說明（需要資料才能判斷，第3條）"), settings.M4_NOTE_CHARS)  # 法條括號裡的字不算缺資料


class LengthRuleTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.wiki = _wiki(Path(self.dir.name))

    def tearDown(self):
        self.dir.cleanup()

    def _run(self, fake: Scripted):
        with regulation_agent.override(model=FunctionModel(fake.__call__)), \
                patch.object(m4, "get_wiki", return_value=self.wiki), \
                question_agent.override(model=FunctionModel(lambda m, i: ModelResponse(parts=[
                    ToolCallPart(i.output_tools[0].name, {"questions": ["甲？"]})]))):
            out = asyncio.run(m4.node(_state(3)))
        # 有待確認問題時第一次判斷存在 m4_clarify["first"]
        return (out.get("regulation") or out["m4_clarify"]["first"]).findings[0]

    def test_long_detail_is_sent_back_then_accepted(self):
        fake = Scripted(_answer(procedure=LONG), _answer(procedure="公告再利用，免申請許可（A法第3條）"))
        f = self._run(fake)
        self.assertEqual(f.procedure, "公告再利用，免申請許可（A法第3條）")
        self.assertEqual(len(fake.retries), 1)
        self.assertIn("procedure", fake.retries[0])

    def test_always_long_is_accepted_on_last_try(self):
        fake = Scripted(_answer(effective=LONG))
        f = self._run(fake)
        self.assertEqual(f.effective, LONG)                            # 照收，不變成「法規檢查失敗」
        self.assertEqual(f.verdict, ANSWER["verdict"])
        self.assertEqual(len(fake.retries), settings.M4_LENGTH_RETRIES)

    def test_reason_limits_depend_on_kind(self):
        data_reason = "需要成分檢測報告才能判斷：附表限定半導體廢水污泥（A法第3條）"     # 缺資料：40 字內
        note_31 = "條" * 31                                                         # 說明：30 字內
        fake = Scripted(_answer(reasons=[data_reason, note_31]), _answer(reasons=[data_reason, "條" * 30]))
        f = self._run(fake)
        self.assertEqual(len(fake.retries), 1)
        self.assertIn("reasons", fake.retries[0])
        self.assertEqual(f.reasons, [data_reason, "條" * 30])

    def test_reasons_cut_to_three(self):
        f = self._run(Scripted(_answer(reasons=[f"原因{i}" for i in range(5)])))
        self.assertEqual(f.reasons, ["原因0", "原因1", "原因2"])

    def test_long_question_sent_back(self):
        fake = Scripted(_answer(questions=["問" * 61 + "？"]), _answer(questions=["貴廠位於哪個園區？"]))
        f = self._run(fake)
        self.assertEqual(f.questions, ["貴廠位於哪個園區？"])
        self.assertIn("questions", fake.retries[0])


class MergedQuestionLengthTests(unittest.TestCase):
    def test_long_merged_question_sent_back(self):
        calls = []

        def fn(messages, info: AgentInfo):
            calls.append(1)
            q = "問" * 70 + "？" if len(calls) == 1 else "貴廠位於哪個園區？"
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"questions": [q]})])
        with question_agent.override(model=FunctionModel(fn)):
            out = asyncio.run(m4._merge_questions(["甲？", "乙？"]))
        self.assertEqual(out, ["貴廠位於哪個園區？"])
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
