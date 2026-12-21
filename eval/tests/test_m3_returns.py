"""Unit tests for ⑥ 修正後仍沒有來源支持的項目退回 ③ 一次（modules/m3_tech_feasibility/returns.py）。
⑥ 的判斷與修正換成假的函式（依用途回答）；③ 的 agent 換成 FunctionModel。不呼叫 LLM、不連網路。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m3_returns
"""
import unittest
from unittest.mock import patch

from tests._fakes import _ev, _json

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RunUsage

from modules.m3_tech_feasibility import node as m3
from modules.m3_tech_feasibility.returns import FAILED, ReturnRequest, ground_with_return, judgment_note
from modules.m3_tech_feasibility.schemas import CodeTrace, Evidence, ProposedTech, RunStats, WasteInput
from modules.m6_grounding import check
from modules.m6_grounding.check import GroundingOptions
from tests._fakes import MemoryCache
from modules.m6_grounding.judge import EvidenceVerdict, ItemVerdict
from modules.m6_grounding.quotes import normalize
from tools.web_search import SearchHit, SearchLog, SearchRecord, Snippet

W = WasteInput(waste_code="D-0902", description="測試污泥", process_code="370001")
URL = "https://www.moenv.gov.tw/a"
SNIP = "這種污泥可作水泥原料，這種污泥含鈣高"


def _tech(app: str) -> ProposedTech:
    return ProposedTech(tech_name=f"{app}技術", application=app, replaced_material="不確定", reason=f"{app}的理由",
                        evidence=[Evidence(claim="可作水泥原料", url=URL, quote="可作水泥原料")])


def _trace() -> CodeTrace:
    return CodeTrace(log=SearchLog(records=[SearchRecord("tech", "q", [URL], hits=[Snippet(URL, "t", SNIP)])]))


class Fake6:
    """假的 ⑥：用途在 fail 中判不支持、在 unavailable 中判摘要找不到依據（全文也抓不到）、其他支持；
    broken 時判斷丟例外（項目未檢查）。修正 agent 一律交不出修正版。每次判斷記 judge 角色 1／1 token。"""

    def __init__(self, fail=(), unavailable=(), broken=False):
        self.fail, self.unavailable, self.broken = set(fail), set(unavailable), broken
        self.judged: list[str] = []
        self.opts = GroundingOptions(cache=MemoryCache(), extract=self._extract, embed_fn=self._embed)

    async def judge(self, w, items, stats, trace):
        if self.broken:
            raise RuntimeError("judge down")
        stats.add(RunUsage(requests=1, input_tokens=1, output_tokens=1), "fake-judge", 0.0, "judge")
        out = {}
        for it in items:
            app = it.tech.application
            self.judged.append(app)
            v = "不支持" if app in self.fail else "摘要找不到依據" if app in self.unavailable else "支持"
            out[it.idx] = ItemVerdict(item=it.idx, application=v, uncovered_sentences=[],
                                      evidence_verdicts=[EvidenceVerdict(evidence_no=k, verdict=v)
                                                         for k in range(1, len(it.tech.evidence) + 1)],
                                      explanation=f"{app}的原文沒有提到這個產品")
        return out

    async def repair(self, w, items, verdicts, stats, trace, search):
        return {}

    async def _extract(self, urls):
        return {u: None for u in urls}

    async def _embed(self, texts):
        return [[1.0] for _ in texts]

    def patches(self):
        return patch.object(check, "judge", self.judge), patch.object(check, "repair", self.repair)


def _proposer(batches: list, calls: list, on_call=None):
    """假的提案者：每次依序交出 batches 的一批（是例外就丟出）；呼叫紀錄 (req, budget) 放進 calls。"""
    async def propose(req: ReturnRequest, budget):
        calls.append((req, budget))
        if on_call:
            on_call()
        out = batches.pop(0)
        if isinstance(out, Exception):
            raise out
        return out
    return propose


async def _run(fake: Fake6, props, proposer, *, trace=None, stats=None, grounding=True):
    trace, stats = trace or _trace(), stats or RunStats()
    p1, p2 = fake.patches()
    with p1, p2:
        out = await ground_with_return(W, props, len(props), stats, trace, fake.opts if grounding else None, proposer)
    return out, trace, stats


class GroundWithReturnTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_item_replaced_in_place(self):
        props = [_tech("用途A"), _tech("用途B"), _tech("用途C")]
        calls = []
        out, trace, _ = await _run(Fake6(fail={"用途B"}), props, _proposer([[_tech("新用途")]], calls))
        self.assertEqual(len(calls), 1)
        req = calls[0][0]
        self.assertEqual(req.slots, 1)
        self.assertEqual({normalize(a) for a in req.banned}, {normalize(a) for a in ["用途A", "用途B", "用途C"]})
        self.assertEqual([t.application for t in req.failed], ["用途B"])
        self.assertEqual([t.application for t in req.kept], ["用途A", "用途C"])
        self.assertIn("用途B的原文沒有提到這個產品", req.notes[0])
        self.assertEqual([g.tech.application for g in out.results], ["用途A", "新用途", "用途C"])
        self.assertEqual(out.results[1].status, "通過")
        self.assertIs(out.results[0].tech, props[0])
        self.assertIs(out.results[2].tech, props[2])
        self.assertEqual(out.slots, {1: 0})
        self.assertEqual([t.application for t in out.new], ["新用途"])
        self.assertEqual(trace.returns["failed_apps"], ["用途B"])
        self.assertEqual(trace.returns["new_apps"], ["新用途"])
        self.assertEqual(trace.returns["new_status"], ["通過"])
        self.assertEqual(len(trace.proposed), 3)
        self.assertEqual(trace.proposed[1]["application"], "用途B")

    async def test_banned_application_dropped(self):
        fake = Fake6(fail={"用途B"})
        calls = []
        props = [_tech("用途A"), _tech("用途B")]
        out, trace, _ = await _run(fake, props, _proposer([[_tech("用途　A"), _tech(" 用途b")]], calls))
        self.assertEqual(trace.returns["dropped"], ["用途　A", " 用途b"])
        self.assertNotIn("用途　A", fake.judged)                 # 不交 ⑥
        self.assertEqual(out.new, [])
        self.assertEqual(out.results[1].status, FAILED)          # 位置保留原本的
        self.assertIs(out.results[1].tech, props[1])

    async def test_duplicate_new_proposals_dropped(self):
        calls = []
        out, trace, _ = await _run(Fake6(fail={"用途A", "用途B"}), [_tech("用途A"), _tech("用途B")],
                                   _proposer([[_tech("新用途"), _tech("新 用途")]], calls))
        self.assertEqual([t.application for t in out.new], ["新用途"])
        self.assertEqual(trace.returns["dropped"], ["新 用途"])

    async def test_fewer_replacements_keep_original(self):
        calls = []
        props = [_tech("用途A"), _tech("用途B"), _tech("用途C")]
        out, _, _ = await _run(Fake6(fail={"用途A", "用途B"}), props, _proposer([[_tech("新用途")]], calls))
        self.assertEqual(calls[0][0].slots, 2)
        self.assertEqual([g.tech.application for g in out.results], ["新用途", "用途B", "用途C"])
        self.assertEqual(out.results[1].status, FAILED)
        self.assertIs(out.results[1].tech, props[1])
        self.assertEqual(out.slots, {0: 0})

    async def test_more_replacements_than_slots_capped(self):
        calls = []
        out, _, _ = await _run(Fake6(fail={"用途A"}), [_tech("用途A"), _tech("用途B")],
                               _proposer([[_tech("新1"), _tech("新2")]], calls))
        self.assertEqual([t.application for t in out.new], ["新1"])

    async def test_unavailable_and_unchecked_not_returned(self):
        calls = []
        out, trace, _ = await _run(Fake6(unavailable={"用途A"}), [_tech("用途A"), _tech("用途B")],
                                   _proposer([[_tech("新用途")]], calls))
        self.assertEqual(out.results[0].status, "全文無法取得")
        self.assertEqual(calls, [])
        self.assertIsNone(trace.returns)
        out, trace, _ = await _run(Fake6(broken=True), [_tech("用途A")], _proposer([[_tech("新用途")]], calls))
        self.assertIsNone(out.results[0].status)
        self.assertEqual(calls, [])
        self.assertIsNone(trace.returns)

    async def test_no_grounding_or_no_proposer_no_return(self):
        calls = []
        out, trace, _ = await _run(Fake6(fail={"用途A"}), [_tech("用途A")], _proposer([[_tech("新")]], calls),
                                   grounding=False)
        self.assertIsNone(out.results[0].status)
        self.assertEqual(calls, [])
        out, trace, _ = await _run(Fake6(fail={"用途A"}), [_tech("用途A")], None)
        self.assertEqual(out.results[0].status, FAILED)
        self.assertIsNone(trace.returns)

    async def test_alternatives_not_returned(self):
        calls = []
        fake = Fake6(fail={"用途A", "替代"})
        p1, p2 = fake.patches()
        trace = _trace()
        with p1, p2:
            out = await ground_with_return(W, [_tech("用途A"), _tech("替代")], 1, RunStats(), trace, fake.opts,
                                           _proposer([[_tech("新用途")]], calls))
        self.assertEqual(calls[0][0].slots, 1)
        self.assertEqual([t.application for t in calls[0][0].failed], ["用途A"])
        self.assertNotIn("替代", calls[0][0].banned)                       # 鎖定與禁用只算主線
        self.assertNotIn("替代", [t.application for t in calls[0][0].kept])
        self.assertEqual([g.tech.application for g in out.results], ["新用途", "替代"])

    async def test_new_proposal_also_grounded_and_not_returned_again(self):
        calls = []
        fake = Fake6(fail={"用途A", "新用途"})
        out, trace, _ = await _run(fake, [_tech("用途A")], _proposer([[_tech("新用途")], [_tech("再新")]], calls))
        self.assertEqual(len(calls), 1)
        self.assertIn("新用途", fake.judged)
        self.assertEqual(out.results[0].tech.application, "新用途")
        self.assertEqual(out.results[0].status, FAILED)
        self.assertEqual(trace.returns["new_status"], [FAILED])

    async def test_return_budget_is_fresh(self):
        calls = []
        await _run(Fake6(fail={"用途A"}), [_tech("用途A")], _proposer([[]], calls))
        budget = calls[0][1]
        self.assertEqual(sum(budget.take("tech") for _ in range(10)), 2)
        self.assertFalse(budget.take("waste"))

    async def test_proposer_failure_keeps_first_result(self):
        calls = []
        props = [_tech("用途A"), _tech("用途B")]
        with self.assertLogs(level="ERROR"):
            out, trace, _ = await _run(Fake6(fail={"用途A"}), props, _proposer([RuntimeError("boom")], calls))
        self.assertEqual([g.tech for g in out.results], props)
        self.assertEqual(out.results[0].status, FAILED)
        self.assertEqual(trace.returns["error"], "RuntimeError")
        self.assertEqual(out.new, [])
        self.assertEqual(out.slots, {})

    async def test_return_phase_marked(self):
        trace, stats = _trace(), RunStats()
        trace.transcript.append({"round": 1, "role": "tech", "text": "{}"})
        stats.add(RunUsage(requests=1, input_tokens=100, output_tokens=10), "m", 0.0, "tech")

        def on_call():
            trace.transcript.append({"round": "退回", "role": "tech", "text": "{}"})
            trace.log.records.append(SearchRecord("tech", "退回查詢", [URL], hits=[Snippet(URL, "t", SNIP)]))
            stats.add(RunUsage(requests=1, input_tokens=5, output_tokens=2), "m", 0.0, "tech")

        calls = []
        out, trace, stats = await _run(Fake6(fail={"用途A"}), [_tech("用途A"), _tech("用途B")],
                                       _proposer([[_tech("新用途")]], calls, on_call), trace=trace, stats=stats)
        self.assertEqual([g.get("phase") for g in trace.grounding], [None, None, "return"])
        self.assertEqual(trace.grounding[2]["application"], "新用途")
        self.assertEqual([r.phase for r in trace.log.records], ["main", "return"])
        self.assertEqual([t.get("phase") for t in trace.transcript], [None, "return"])
        self.assertEqual(trace.returns["tokens"], {"tech": {"input": 5, "output": 2}, "judge": {"input": 1, "output": 1}})
        self.assertEqual(trace.returns["searches"], 1)


class JudgmentNoteTests(unittest.TestCase):
    def test_note_uses_second_round_and_explanation(self):
        rec = lambda expl: {"application_check": "不支持", "evidence_checks": ["支持"],   # noqa: E731
                            "evidence": [{"claim": "含鈣", "url": URL, "quote": "q"}],
                            "verdict": {"explanation": expl}, "uncovered_sentences": []}
        note = judgment_note({"first": rec("第一輪"), "repaired": True, "second": rec("驗收輪")})
        self.assertIn("用途：不支持", note)
        self.assertIn("證據 1（含鈣）：支持", note)
        self.assertIn("說明：驗收輪", note)
        self.assertNotIn("第一輪", note)
        self.assertNotIn("修正 agent 沒有交出修正版", note)

    def test_note_without_evidence_or_fix(self):
        note = judgment_note({"first": None, "repaired": False, "second": None})
        self.assertIn("原本沒有任何證據", note)
        self.assertIn("修正 agent 沒有交出修正版", note)


if __name__ == "__main__":
    unittest.main()
