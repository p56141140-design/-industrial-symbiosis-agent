"""Unit tests for 模組 6 的檢查與修正流程（modules/m6_grounding/check.py）與 ③ 的接法。
判斷與修正換成假的函式；不呼叫 LLM、不連網路。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m6_check
"""
import unittest
from unittest.mock import patch

from modules.m3_tech_feasibility.schemas import CodeTrace, Evidence, ProposedTech, RunStats, WasteInput
from modules.m6_grounding import check
from modules.m6_grounding.check import GroundingOptions, ground
from tests._fakes import MemoryCache
from modules.m6_grounding.judge import EvidenceVerdict, ItemVerdict
from tools.web_search import SearchLog, SearchRecord, Snippet

W = WasteInput(waste_code="D-0902", description="測試污泥", process_code="370001")
URL = "https://www.moenv.gov.tw/a"
SNIP = "這種污泥可作水泥原料，這種污泥含鈣高"


def _tech(i, evidence=True):
    ev = [Evidence(claim="可作水泥原料", url=URL, quote="可作水泥原料")] if evidence else []
    return ProposedTech(tech_name=f"技術{i}", application=f"用途{i}", replaced_material="不確定", reason=f"理由{i}",
                        evidence=ev)


URL2 = "https://www.moenv.gov.tw/b"
SNIP2 = "這種污泥含鈣，可作為水泥原料"


def _trace():
    return CodeTrace(log=SearchLog(records=[SearchRecord("tech", "q", [URL, URL2], hits=[
        Snippet(URL, "t", SNIP), Snippet(URL2, "t", SNIP2)])]))


def _two(i, url2=URL2):
    """兩條證據：證據 1 在 URL、證據 2 在 url2。"""
    return ProposedTech(tech_name=f"技術{i}", application=f"用途{i}", replaced_material="不確定", reason=f"理由{i}",
                        evidence=[Evidence(claim="可作水泥原料", url=URL, quote="可作水泥原料"),
                                  Evidence(claim="含鈣", url=url2, quote="這種污泥含鈣")])


def _v(i, spec, n=1):
    """spec 是字串：用途與每條證據都是同一個判斷；是 (用途, [各條證據]) 時逐條指定，
    再加第三個元素時是理由中未附證據的句子。"""
    app, evs, uncovered = (spec, [spec] * n, []) if isinstance(spec, str) else (*spec[:2], list(spec[2:3] and spec[2]))
    return ItemVerdict(item=i, application=app, evidence_verdicts=[EvidenceVerdict(evidence_no=k, verdict=v)
                                                          for k, v in enumerate(evs, 1)],
                       uncovered_sentences=uncovered, explanation=f"說明{i}")


class Fakes:
    """judge：依序回傳 rounds 中的 {編號: 判斷}；repair：依 fix 決定哪些項目修成功。"""

    def __init__(self, rounds, fix=(), fulltext=None, fix_with=None):
        self.rounds, self.fix, self.judge_calls, self.repair_calls = list(rounds), set(fix), [], []
        self.fix_with = fix_with or {}                  # {編號: 修正後的項目}（指定修正版的證據）
        self.opts = GroundingOptions(cache=MemoryCache(), extract=self._extract, embed_fn=self._embed)
        self.fulltext, self.extract_calls, self.judged = fulltext, [], []

    async def judge(self, w, items, stats, trace):
        self.judge_calls.append([(it.idx, bool(it.passages)) for it in items])
        self.judged.append(items)
        verdicts = self.rounds.pop(0)
        return {it.idx: _v(it.idx, verdicts[it.idx], len(it.tech.evidence)) for it in items}

    async def repair(self, w, items, verdicts, stats, trace, search):
        self.repair_calls.append({it.idx: verdicts[it.idx] for it in items})
        out = {it.idx: it.tech.model_copy(update={"reason": "修正後的理由"}) for it in items if it.idx in self.fix}
        return {**out, **{i: t for i, t in self.fix_with.items() if i in {it.idx for it in items}}}

    async def _extract(self, urls):
        self.extract_calls.append(list(urls))
        ft = self.fulltext
        return {u: ft.get(u) if isinstance(ft, dict) else ft for u in urls}

    async def _embed(self, texts):
        return [[1.0] for _ in texts]

    def patches(self):
        return patch.object(check, "judge", self.judge), patch.object(check, "repair", self.repair)


async def _ground(fakes, techs):
    trace = _trace()
    p1, p2 = fakes.patches()
    with p1, p2:
        got = await ground(W, techs, RunStats(), trace, fakes.opts)
    return [(g.tech, g.status) for g in got], trace


async def _ground_full(fakes, techs):
    """同 _ground，但回傳 GroundedTech（含逐條判斷）。"""
    trace = _trace()
    p1, p2 = fakes.patches()
    with p1, p2:
        got = await ground(W, techs, RunStats(), trace, fakes.opts)
    return got, trace


class GroundTests(unittest.IsolatedAsyncioTestCase):
    async def test_supported_first_time_is_pass(self):
        fakes = Fakes([{1: "支持"}])
        [(tech, status)], _ = await _ground(fakes, [_tech(1)])
        self.assertEqual(status, "通過")
        self.assertEqual(fakes.repair_calls, [])

    async def test_partial_support_repaired_becomes_repaired_pass(self):
        fakes = Fakes([{1: "不支持"}, {1: "支持"}], fix={1})
        [(tech, status)], trace = await _ground(fakes, [_tech(1)])
        self.assertEqual((status, tech.reason), ("修正後通過", "修正後的理由"))
        self.assertEqual(trace.grounding[0]["first"]["outcome"], "不支持")
        self.assertTrue(trace.grounding[0]["repaired"])

    async def test_still_unsupported_keeps_original(self):
        fakes = Fakes([{1: "不支持"}, {1: "不支持"}], fix={1})
        [(tech, status)], _ = await _ground(fakes, [_tech(1)])
        self.assertEqual((status, tech.reason), ("沒有來源支持", "理由1"))

    async def test_no_evidence_goes_to_repair(self):
        fakes = Fakes([{2: "支持"}])
        got, trace = await _ground(fakes, [_tech(1, evidence=False), _tech(2)])
        self.assertEqual(fakes.judge_calls, [[(2, False)]])          # 沒有證據的不送判斷
        self.assertEqual(fakes.repair_calls, [{1: None}])           # 直接送修正，沒有判斷說明
        self.assertEqual([s for _, s in got], ["沒有來源支持", "通過"])
        self.assertIsNone(trace.grounding[0]["first"])

    async def test_paywall_marked_unavailable(self):
        fakes = Fakes([{1: "摘要找不到依據"}], fulltext=None)
        [(_, status)], _ = await _ground(fakes, [_tech(1)])
        self.assertEqual(status, "全文無法取得")
        self.assertEqual(len(fakes.repair_calls), 1)

    async def test_fulltext_then_supported_is_pass(self):
        fakes = Fakes([{1: "摘要找不到依據"}, {1: "支持"}], fulltext="全文段落提到可作水泥原料。" * 30)
        [(_, status)], trace = await _ground(fakes, [_tech(1)])
        self.assertEqual(status, "通過")
        self.assertEqual(fakes.judge_calls, [[(1, False)], [(1, True)]])   # 第二次判斷附全文段落
        self.assertTrue(trace.grounding[0]["first"]["fulltext_used"])

    async def test_one_judge_call_per_round(self):
        # 3 項：一項支持、一項不支持（修好）、一項摘要找不到（全文有內容後支持）→ 判斷 3 次（第一次、全文、驗收）
        fakes = Fakes([{1: "支持", 2: "不支持", 3: "摘要找不到依據"}, {3: "支持"}, {2: "支持"}], fix={2},
                      fulltext="全文段落提到可作水泥原料。" * 30)
        got, _ = await _ground(fakes, [_tech(1), _tech(2), _tech(3)])
        self.assertEqual(len(fakes.judge_calls), 3)
        self.assertEqual([s for _, s in got], ["通過", "修正後通過", "通過"])

    async def test_bad_quote_is_stripped_before_judging(self):
        bad = ProposedTech(tech_name="t", application="a", replaced_material="不確定", reason="r",
                           evidence=[Evidence(claim="c", url=URL, quote="摘要裡沒有這句")])
        fakes = Fakes([])
        [(_, status)], _ = await _ground(fakes, [bad])
        self.assertEqual(fakes.judge_calls, [])
        self.assertEqual(status, "沒有來源支持")

    async def test_identical_evidence_merged_before_judging(self):
        # 同一條證據（網址、引句、說法都相同）寫了兩次：⑥ 只判一次，不會一次支持、一次不支持（最終審查 minor 3）
        e = Evidence(claim="可作水泥原料", url=URL, quote="可作水泥原料")
        dup = ProposedTech(tech_name="t", application="a", replaced_material="不確定", reason="r",
                           evidence=[e, e.model_copy()])
        fakes = Fakes([{1: "支持"}])
        got, _ = await _ground_full(fakes, [dup])
        self.assertEqual([len(it.tech.evidence) for it in fakes.judged[0]], [1])
        self.assertEqual((len(got[0].tech.evidence), got[0].evidence_checks), (1, ["支持"]))

    async def test_identical_evidence_in_repair_merged_before_rejudging(self):
        e = Evidence(claim="可作水泥原料", url=URL, quote="可作水泥原料")
        fixed = _tech(1).model_copy(update={"reason": "修正後的理由", "evidence": [e, e.model_copy()]})
        fakes = Fakes([{1: "不支持"}, {1: "支持"}], fix_with={1: fixed})
        got, _ = await _ground_full(fakes, [_tech(1)])
        self.assertEqual([len(it.tech.evidence) for it in fakes.judged[1]], [1])
        self.assertEqual((got[0].status, got[0].evidence_checks), ("修正後通過", ["支持"]))

    async def test_judge_failure_leaves_status_empty(self):
        async def broken(*a, **k):
            raise RuntimeError("judge down")
        fakes = Fakes([])
        trace = _trace()
        with patch.object(check, "judge", broken):
            got = await ground(W, [_tech(1)], RunStats(), trace, fakes.opts)
        self.assertEqual([g.status for g in got], [None])
        self.assertEqual(trace.grounding[0]["error"], "RuntimeError")


LONG = "全文段落提到可作水泥原料，也提到含鈣。" * 30


class EvidenceLevelTests(unittest.IsolatedAsyncioTestCase):
    """⑥ 逐條判斷、全文逐條後備（子專案 2 追加 Task 2）。"""

    async def test_all_supported_is_support(self):
        fakes = Fakes([{1: "支持"}])
        _, trace = await _ground(fakes, [_two(1)])
        f = trace.grounding[0]["first"]
        self.assertEqual((f["outcome"], f["evidence_checks"], f["application_check"]),
                         ("支持", ["支持", "支持"], "支持"))

    async def test_partial_fetch_marks_each_evidence(self):
        # 證據 1 的全文抓得到但沒支持、證據 2 是付費期刊抓不到 → 1 不支持、2 全文無法取得，整項不支持（Review Focus 1）
        fakes = Fakes([{1: ("支持", ["摘要找不到依據", "摘要找不到依據"])}, {1: ("支持", ["不支持", "不支持"])}],
                      fulltext={URL: LONG})
        _, trace = await _ground(fakes, [_two(1)])
        f = trace.grounding[0]["first"]
        self.assertEqual((f["evidence_checks"], f["application_check"], f["outcome"]),
                         (["不支持", "全文無法取得"], "支持", "不支持"))
        self.assertEqual(set(f["passages"]), {URL})

    async def test_same_url_fetched_once(self):
        # 兩條證據同一個網址、都摘要找不到依據 → 全文只抓一次，兩條都拿到段落（Review Focus 3）
        fakes = Fakes([{1: ("支持", ["摘要找不到依據", "摘要找不到依據"])}, {1: "支持"}], fulltext=LONG)
        _, trace = await _ground(fakes, [_two(1, url2=URL)])
        self.assertEqual(fakes.extract_calls, [[URL]])
        self.assertEqual(list(fakes.judged[1][0].passages), [URL])
        self.assertEqual(trace.grounding[0]["first"]["evidence_checks"], ["支持", "支持"])

    def test_item_outcome_by_claim(self):
        # 以說法為單位：同一句說法有一條證據支持就算支持；否則有全文無法取得 → 全文無法取得；否則不支持；整項一票否決
        rows = [
            (["支持", "不支持"], ["甲", "甲"], "支持"),
            (["全文無法取得", "不支持"], ["甲", "甲"], "全文無法取得"),
            (["不支持", "不支持"], ["甲", "甲"], "不支持"),
            (["支持", "不支持"], ["甲", "乙"], "不支持"),
            (["支持", "全文無法取得"], ["甲", "乙"], "全文無法取得"),
            (["支持", "不支持"], ["甲", " 甲 "], "支持"),              # 前後空白不算不同說法
        ]
        for checks, claims, want in rows:
            with self.subTest(checks=checks, claims=claims):
                self.assertEqual(check.item_outcome("支持", checks, claims), want)
        self.assertEqual(check.item_outcome("不支持", ["支持"], ["甲"]), "不支持")

    async def test_one_supported_source_per_claim_is_enough(self):
        # 同一句說法附兩個網址，一個支持、一個不支持 → 整項通過、不送修；逐條判斷照實保留（交接單標出不支持的那條）
        ev = [Evidence(claim="可作水泥原料", url=URL, quote="可作水泥原料"),
              Evidence(claim="可作水泥原料", url=URL2, quote="可作為水泥原料")]
        tech = ProposedTech(tech_name="t", application="a", replaced_material="不確定", reason="r", evidence=ev)
        fakes = Fakes([{1: ("支持", ["支持", "不支持"])}])
        got, _ = await _ground_full(fakes, [tech])
        self.assertEqual((got[0].status, got[0].evidence_checks), ("通過", ["支持", "不支持"]))
        self.assertEqual(fakes.repair_calls, [])

    async def test_application_unavailable_when_any_url_unfetched(self):
        # 用途摘要找不到依據、兩個網址只抓到一個且沒有支持 → 用途標全文無法取得，不是不支持
        fakes = Fakes([{1: ("摘要找不到依據", ["支持", "支持"])}, {1: ("不支持", ["支持", "支持"])}],
                      fulltext={URL: LONG})
        _, trace = await _ground(fakes, [_two(1)])
        f = trace.grounding[0]["first"]
        self.assertEqual((f["application_check"], f["evidence_checks"], f["outcome"]),
                         ("全文無法取得", ["支持", "支持"], "全文無法取得"))


def _fixed_at_url2(i):
    """修正版：證據換成 URL2。"""
    return ProposedTech(tech_name=f"技術{i}", application=f"用途{i}", replaced_material="不確定", reason="修正後的理由",
                        evidence=[Evidence(claim="含鈣", url=URL2, quote="這種污泥含鈣")])


class UncoveredSentenceTests(unittest.IsolatedAsyncioTestCase):
    """理由中有未附證據的句子 → 整項不支持（計畫 2026-10-28 Task 2）。"""

    def test_item_outcome_uncovered_is_unsupported(self):
        self.assertEqual(check.item_outcome("支持", ["支持"], ["甲"], ["理由裡的一句"]), "不支持")
        self.assertEqual(check.item_outcome("支持", ["全文無法取得"], ["甲"], ["理由裡的一句"]), "不支持")
        self.assertEqual(check.item_outcome("支持", ["支持"], ["甲"], []), "支持")

    async def test_uncovered_goes_to_repair_and_fixed_passes(self):
        fakes = Fakes([{1: ("支持", ["支持"], ["理由1"])}, {1: "支持"}], fix={1})
        [(tech, status)], trace = await _ground(fakes, [_tech(1)])
        g = trace.grounding[0]
        self.assertEqual((status, g["first"]["outcome"]), ("修正後通過", "不支持"))
        self.assertEqual(list(fakes.repair_calls[0]), [1])
        self.assertEqual((g["first"]["uncovered_sentences"], g["second"]["uncovered_sentences"]), (["理由1"], []))
        self.assertEqual(g["checks"]["uncovered"], [])                  # 交出的修正版
        self.assertEqual((g["first"]["reason"], g["second"]["reason"]), ("理由1", "修正後的理由"))   # 校準表要給人看理由

    async def test_uncovered_not_fixed_is_unsupported(self):
        fakes = Fakes([{1: ("支持", ["支持"], ["理由1"])}])
        [(_, status)], trace = await _ground(fakes, [_tech(1)])
        self.assertEqual(status, "沒有來源支持")
        self.assertEqual(trace.grounding[0]["checks"]["uncovered"], ["理由1"])

    async def test_rejudge_with_fulltext_uses_its_uncovered(self):
        # 全文再判斷時，未附證據的句子用再判斷那一次（和交給修正 agent 的說明同一次）
        fakes = Fakes([{1: ("支持", ["摘要找不到依據"], ["理由1"])}, {1: ("支持", ["支持"], [])}], fulltext=LONG)
        [(_, status)], trace = await _ground(fakes, [_tech(1)])
        self.assertEqual((status, trace.grounding[0]["first"]["uncovered_sentences"]), ("通過", []))


class SharedEvidenceTests(unittest.IsolatedAsyncioTestCase):
    """跨項目共用同一條證據：各項分開判斷、不統一；共用證據的紀錄於 2026-11-11 刪除（穩定性指標不再使用）。"""

    async def test_shared_evidence_judged_separately_and_not_recorded(self):
        fakes = Fakes([{1: "支持", 2: "不支持"}])
        got, trace = await _ground(fakes, [_tech(1), _tech(2)])     # 兩項都是同一條證據
        self.assertEqual([s for _, s in got], ["通過", "沒有來源支持"])
        self.assertFalse(hasattr(trace, "shared_evidence"))


class FinalStatusTests(unittest.IsolatedAsyncioTestCase):
    """狀態規則表（使用者 2026-10-27 決定；子專案 2 追加 Task 3）。"""

    def test_final_status_table(self):
        # （第一輪, 有修正版, 驗收, 驗收失敗）→（最後狀態, 交出修正版）；判斷失敗那一列見 test_judge_failure_leaves_status_empty
        rows = [
            (("支持", False, None, False), ("通過", False)),
            (("全文無法取得", False, None, False), ("全文無法取得", False)),
            (("全文無法取得", True, "全文無法取得", False), ("全文無法取得", False)),
            (("全文無法取得", True, "支持", False), ("修正後通過", True)),
            (("全文無法取得", True, "不支持", False), ("全文無法取得", False)),
            (("不支持", True, "支持", False), ("修正後通過", True)),
            ((None, True, "支持", False), ("修正後通過", True)),
            (("不支持", True, "全文無法取得", False), ("全文無法取得", True)),
            ((None, True, "全文無法取得", False), ("全文無法取得", True)),
            (("不支持", False, None, False), ("沒有來源支持", False)),
            ((None, False, None, False), ("沒有來源支持", False)),
            (("不支持", True, "不支持", False), ("沒有來源支持", False)),
            # 驗收失敗：交出原本的版本，狀態用第一輪的結果（計畫 2026-10-28 Task 7）
            (("不支持", True, None, True), ("沒有來源支持", False)),
            ((None, True, None, True), ("沒有來源支持", False)),
            (("全文無法取得", True, None, True), ("全文無法取得", False)),
        ]
        for args, want in rows:
            with self.subTest(args=args):
                self.assertEqual(check.final_status(*args), want)

    async def test_repaired_unavailable_delivers_repaired_url(self):
        # 原本沒有證據 → 修正版網址 B 全文抓不到 → 全文無法取得，交接單的來源是 B（不是 llm_inference）
        from core.contracts import Source
        from modules.m3_tech_feasibility.candidates import to_candidate
        fakes = Fakes([{1: "摘要找不到依據"}], fix_with={1: _fixed_at_url2(1)}, fulltext=None)
        [g], trace = await _ground_full(fakes, [_tech(1, evidence=False)])
        self.assertEqual((g.status, g.tech.reason), ("全文無法取得", "修正後的理由"))
        c = to_candidate(g.tech, trace.log, Source(source_type="llm_inference", reference="推論"), g.status,
                         g.evidence_checks, g.application_check)
        self.assertEqual([(s.reference, s.check) for s in c.sources], [(URL2, "全文無法取得")])
        self.assertEqual(trace.grounding[0]["delivered"], "repaired")

    async def test_first_unavailable_then_repair_unsupported_keeps_original(self):
        # 第一輪全文無法取得（網址 A）→ 修正版（網址 B）驗收不支持 → 全文無法取得，交出原本的（網址 A）
        fakes = Fakes([{1: "摘要找不到依據"}, {1: "不支持"}], fix_with={1: _fixed_at_url2(1)}, fulltext=None)
        [g], trace = await _ground_full(fakes, [_tech(1)])
        self.assertEqual((g.status, g.tech.source_urls), ("全文無法取得", [URL]))
        self.assertEqual((g.evidence_checks, g.application_check), (["全文無法取得"], "全文無法取得"))
        self.assertEqual(trace.grounding[0]["delivered"], "original")

    async def test_record_has_delivered_checks(self):
        fakes = Fakes([{1: "不支持"}, {1: "支持"}], fix={1})
        [g], trace = await _ground_full(fakes, [_tech(1)])
        rec = trace.grounding[0]
        self.assertEqual((rec["delivered"], rec["checks"]), ("repaired", {"application": "支持", "evidence": ["支持"], "uncovered": []}))
        self.assertEqual((g.status, g.evidence_checks), ("修正後通過", ["支持"]))


class RejudgeOverridesTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejudge_with_fulltext_overrides_first_answer(self):
        # 用途摘要找不到依據 → 網址的全文被抓來；證據 1 第一次（只看摘要）不支持、看過全文後支持 → 用看過全文的判斷（最終審查 Important 1）
        fakes = Fakes([{1: ("摘要找不到依據", ["不支持"])}, {1: "支持"}], fulltext=LONG)
        [(_, status)], trace = await _ground(fakes, [_tech(1)])
        f = trace.grounding[0]["first"]
        self.assertEqual((f["evidence_checks"], f["application_check"], f["outcome"], status),
                         (["支持"], "支持", "支持", "通過"))

    async def test_rejudge_without_its_fulltext_keeps_first_answer(self):
        # 證據 2 的網址抓不到全文：再判斷時沒看到它的全文，維持第一次的「不支持」
        fakes = Fakes([{1: ("摘要找不到依據", ["支持", "不支持"])}, {1: "支持"}], fulltext={URL: LONG})
        _, trace = await _ground(fakes, [_two(1)])
        self.assertEqual(trace.grounding[0]["first"]["evidence_checks"], ["支持", "不支持"])


class SnippetDedupTests(unittest.TestCase):
    def test_items_dedup_snippets_of_same_url(self):
        # 同一個網址在不同次搜尋的相同摘要只送一次（⑥、修正 agent、result.json 共用；審查 Minor 6）
        trace = CodeTrace(log=SearchLog(records=[
            SearchRecord("tech", "q1", [URL], hits=[Snippet(URL, "t", SNIP)]),
            SearchRecord("tech", "q2", [URL], hits=[Snippet(URL, "t", SNIP)]),
            SearchRecord("tech", "q3", [URL], hits=[Snippet(URL, "t", "另一段摘要")])]))
        [item] = check._items({1: _tech(1)}, trace)
        self.assertEqual(item.snippets, {URL: [SNIP, "另一段摘要"]})


class M6StationTests(unittest.TestCase):
    def test_no_items_is_not_passed_and_says_why(self):
        # 沒有任何項目（例如 ③ 整題失敗）時維持不通過，文字要說清楚（審查 Minor 7；使用者 2026-10-26 決定）
        from modules.m6_grounding import node as m6
        report = m6.node({})["grounding"]
        self.assertEqual(report.outcome, "不通過")
        self.assertEqual(report.summary, "沒有任何項目，無法確認來源")


class RejudgeFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejudge_failure_uses_first_round_outcome(self):
        # 驗收（第二輪判斷）失敗時，修正版沒被驗收過、不採用；交出的原本版本第一輪判過不支持 → 沒有來源支持
        # （原本標未檢查會丟掉這個資訊；計畫 2026-10-28 Task 7）
        fakes = Fakes([{1: "不支持", 2: "支持"}], fix={1})
        calls = {"n": 0}

        async def judge_then_fail(w, items, stats, trace):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("judge down")
            return await fakes.judge(w, items, stats, trace)
        trace = _trace()
        with patch.object(check, "judge", judge_then_fail), patch.object(check, "repair", fakes.repair):
            got = await ground(W, [_tech(1), _tech(2)], RunStats(), trace, fakes.opts)
        self.assertEqual([g.status for g in got], ["沒有來源支持", "通過"])
        self.assertEqual(got[0].tech.reason, "理由1")                     # 沒驗收過的修正版不採用
        self.assertEqual(trace.grounding[0]["final"], "沒有來源支持")
        self.assertEqual(trace.grounding[0]["second_error"], "RuntimeError")
        # 交出的是原本的版本，顯示第一輪對它的逐條判斷（使用者 2026-10-27 決定）
        self.assertEqual((got[0].evidence_checks, got[0].application_check), (["不支持"], "不支持"))
        self.assertEqual(trace.grounding[0]["checks"], {"application": "不支持", "evidence": ["不支持"], "uncovered": []})

    async def test_trace_records_fix_even_when_rejudge_fails(self):
        # 修正版交出、驗收丟例外：紀錄仍要有修正版的理由與證據，eval 才算得出刪改句數
        fakes = Fakes([{1: "不支持"}], fix={1})
        calls = {"n": 0}

        async def judge_then_fail(w, items, stats, trace):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("judge down")
            return await fakes.judge(w, items, stats, trace)
        trace = _trace()
        with patch.object(check, "judge", judge_then_fail), patch.object(check, "repair", fakes.repair):
            await ground(W, [_tech(1)], RunStats(), trace, fakes.opts)
        entry = trace.grounding[0]
        self.assertEqual(entry["second_error"], "RuntimeError")
        self.assertEqual(entry["fix"]["reason"], "修正後的理由")
        self.assertIsInstance(entry["fix"]["evidence"], list)

    async def test_judge_failure_has_no_checks(self):
        # 第一輪判斷就失敗：沒有任何判斷，逐條留空
        async def broken(*a, **k):
            raise RuntimeError("judge down")
        trace = _trace()
        with patch.object(check, "judge", broken):
            [g] = await ground(W, [_tech(1)], RunStats(), trace, Fakes([]).opts)
        self.assertEqual((g.status, g.evidence_checks, g.application_check), (None, [None], None))


