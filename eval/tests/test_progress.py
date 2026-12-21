"""Unit tests for 進度訊息（core/progress.py）：各站送出「目前進行」與階段，api 轉成 SSE status。
No network calls, no LLM.

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_progress
"""
import asyncio
import unittest
from typing import TypedDict

import tests._fakes  # noqa: F401  （把 backend 加進 sys.path）

from langgraph.graph import END, START, StateGraph

from core import progress


class _S(TypedDict, total=False):
    x: int


async def _inner_step(n: int) -> None:
    await asyncio.sleep(0)
    progress.report(f"子任務 {n}")


async def _node(state: _S) -> dict:
    with progress.bind("m3"):
        await asyncio.gather(_inner_step(1), _inner_step(2))
    return {"x": 1}


class ProgressTests(unittest.IsolatedAsyncioTestCase):
    def test_report_outside_graph_is_noop(self):
        # 單元測試直接呼叫各站 node（不在 graph 裡）時不能出錯
        with progress.bind("m3"):
            progress.report("x")
        progress.report("沒有 bind 也不出錯")

    async def test_events_reach_stream(self):
        g = StateGraph(_S)
        g.add_node("n", _node)
        g.add_edge(START, "n")
        g.add_edge("n", END)
        events = [e async for e in g.compile().astream({}, stream_mode="custom")]
        self.assertEqual(events[0], {"station": "m3", "kind": "start", "text": "目前進行技術篩選（約需數分鐘，請稍候）"})
        self.assertEqual(sorted(e["text"] for e in events[1:]), ["子任務 1", "子任務 2"])
        self.assertTrue(all(e["kind"] == "step" and e["station"] == "m3" for e in events[1:]))

    def test_wait_hints(self):
        # 費時的站在「目前進行」後面提示要等多久；① 是對話本身、很快，不加
        self.assertEqual(set(progress.WAIT_HINTS), {"m3", "m4", "m6"})
        self.assertTrue(all(v == "（約需數分鐘，請稍候）" for v in progress.WAIT_HINTS.values()))

    def test_running_labels(self):
        self.assertEqual(progress.RUNNING_LABELS,
                         {"m1": "需求訪談", "m3": "技術篩選", "m4": "法規風險確認", "m6": "來源確認"})


if __name__ == "__main__":
    unittest.main()
