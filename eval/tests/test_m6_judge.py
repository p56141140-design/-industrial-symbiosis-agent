"""Unit tests for 模組 6 的來源判斷（modules/m6_grounding/judge.py）。agent 換成假回答（FunctionModel），不呼叫 LLM。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m6_judge
"""
import unittest

from pydantic_ai.models.function import AgentInfo, FunctionModel

from modules.m3_tech_feasibility.schemas import CodeTrace, Evidence, ProposedTech, RunStats, WasteInput
from modules.m6_grounding.judge import CheckItem, build_judge_prompt, judge, judge_agent
from tests._fakes import _out

W = WasteInput(waste_code="D-0902", description="測試污泥", process_code="370001", process_name="廢水處理程序")
URL = "https://www.moenv.gov.tw/a"


def _item(i, passages=None, n_evidence=1):
    tech = ProposedTech(tech_name=f"技術{i}", application=f"用途{i}", replaced_material="不確定", reason=f"理由{i}",
                        evidence=[Evidence(claim=f"說法{i}-{k}" if k > 1 else f"說法{i}", url=URL,
                                           quote=f"引句{i}-{k}" if k > 1 else f"引句{i}")
                                  for k in range(1, n_evidence + 1)])
    return CheckItem(idx=i, tech=tech, snippets={URL: [f"摘要{i}含引句{i}"]}, passages=dict(passages or {}))


def _verdict(i, verdict="支持", n_evidence=1):
    return {"item": i, "application": verdict,
            "evidence_verdicts": [{"evidence_no": k, "verdict": verdict} for k in range(1, n_evidence + 1)],
            "uncovered_sentences": [], "explanation": "說明"}


class JudgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_judge_one_call_for_all_items(self):
        calls = {"n": 0}

        def fn(messages, info: AgentInfo):
            calls["n"] += 1
            return _out(info, {"items": [_verdict(1), _verdict(2, "不支持"), _verdict(3, "摘要找不到依據")]})
        with judge_agent.override(model=FunctionModel(fn)):
            got = await judge(W, [_item(1), _item(2), _item(3)], RunStats(), CodeTrace())
        self.assertEqual(calls["n"], 1)
        self.assertEqual({k: v.application for k, v in got.items()}, {1: "支持", 2: "不支持", 3: "摘要找不到依據"})

    async def test_judge_requires_every_item_exactly_once(self):
        answers = [{"items": [_verdict(1)]},                                # 漏第 2 項
                   {"items": [_verdict(1), _verdict(2), _verdict(2)]},      # 第 2 項重複
                   {"items": [_verdict(1), _verdict(2)]}]
        calls = {"n": 0}

        def fn(messages, info: AgentInfo):
            calls["n"] += 1
            return _out(info, answers[calls["n"] - 1])
        with judge_agent.override(model=FunctionModel(fn)):
            got = await judge(W, [_item(1), _item(2)], RunStats(), CodeTrace())
        self.assertEqual(calls["n"], 3)
        self.assertEqual(sorted(got), [1, 2])

    async def test_judge_requires_every_evidence_exactly_once(self):
        # 逐條判斷：漏答某條證據、重複或編號超出都要重答，不能默默少判一條（子專案 2 追加 Review Focus 2）
        missing = _verdict(1, n_evidence=2)
        missing["evidence_verdicts"] = missing["evidence_verdicts"][:1]
        extra = _verdict(1, n_evidence=3)
        answers = [{"items": [missing]}, {"items": [extra]}, {"items": [_verdict(1, n_evidence=2)]}]
        seen = []

        def fn(messages, info: AgentInfo):
            seen.append(any(p.part_kind == "retry-prompt" for m in messages for p in m.parts))
            return _out(info, answers[len(seen) - 1])
        with judge_agent.override(model=FunctionModel(fn)):
            got = await judge(W, [_item(1, n_evidence=2)], RunStats(), CodeTrace())
        self.assertEqual(seen, [False, True, True])
        self.assertEqual([e.evidence_no for e in got[1].evidence_verdicts], [1, 2])

    async def test_judge_rejects_duplicate_evidence_number(self):
        # 同一條證據答兩次（[1, 1]）條數雖然對，仍漏了第 2 條，要重答（最終審查 minor 5）
        dup = _verdict(1, n_evidence=2)
        dup["evidence_verdicts"][1]["evidence_no"] = 1
        answers = [{"items": [dup]}, {"items": [_verdict(1, n_evidence=2)]}]
        seen = []

        def fn(messages, info: AgentInfo):
            seen.append(any(p.part_kind == "retry-prompt" for m in messages for p in m.parts))
            return _out(info, answers[len(seen) - 1])
        with judge_agent.override(model=FunctionModel(fn)):
            got = await judge(W, [_item(1, n_evidence=2)], RunStats(), CodeTrace())
        self.assertEqual(seen, [False, True])
        self.assertEqual([e.evidence_no for e in got[1].evidence_verdicts], [1, 2])

    async def _judge_uncovered(self, answers_uncovered):
        """理由「污泥含氟化鈣８０％，可作煉鋼助熔劑。」的項目；依序回答 answers_uncovered，回傳（是否重答的紀錄, 判斷）。"""
        item = _item(1)
        item.tech.reason = "污泥含氟化鈣８０％，可作煉鋼助熔劑。"
        answers = [{"items": [{**_verdict(1), "uncovered_sentences": u}]} for u in answers_uncovered]
        seen = []

        def fn(messages, info: AgentInfo):
            seen.append(any(p.part_kind == "retry-prompt" for m in messages for p in m.parts))
            return _out(info, answers[len(seen) - 1])
        with judge_agent.override(model=FunctionModel(fn)):
            got = await judge(W, [item], RunStats(), CodeTrace())
        return seen, got

    async def test_uncovered_sentence_must_come_from_reason(self):
        # 未附證據的句子要逐字抄理由，編造的句子要重答；全形與空白不算不同（計畫 2026-10-28 Task 1）
        seen, got = await self._judge_uncovered([["理由裡沒有這一句話"], ["可作煉鋼 助熔劑"]])
        self.assertEqual(seen, [False, True])
        self.assertEqual(got[1].uncovered_sentences, ["可作煉鋼 助熔劑"])

    async def test_blank_or_fragment_uncovered_sentence_is_rejected(self):
        # 空白或正規化後少於 6 個字的片段一定「出現在理由裡」，不擋會讓沒問題的項目被判不支持（總審查 Important 1）
        seen, got = await self._judge_uncovered([[""], ["。"], []])
        self.assertEqual(seen, [False, True, True])
        self.assertEqual(got[1].uncovered_sentences, [])

    def test_uncovered_sentences_is_required(self):
        # 必填：模型不能省略這一欄而被當成每一句都有證據
        from pydantic import ValidationError
        from modules.m6_grounding.judge import ItemVerdict
        bad = {k: v for k, v in _verdict(1).items() if k != "uncovered_sentences"}
        with self.assertRaises(ValidationError):
            ItemVerdict(**bad)

    def test_prompt_closing_asks_for_uncovered_sentences(self):
        # 提示詞最後的指示也提到未附證據的句子，比較不容易漏（總審查 minor 4）
        self.assertIn("理由中未附證據的句子", build_judge_prompt(W, [_item(1)]).splitlines()[-1])

    def test_prompt_groups_passages_by_url(self):
        text = build_judge_prompt(W, [_item(1, passages={URL: ["段落甲", "段落乙"]})])
        self.assertIn(f"[全文段落] {URL}：段落甲", text)
        self.assertIn(f"[全文段落] {URL}：段落乙", text)

    def test_prompt_lists_claims_quotes_and_snippets(self):
        text = build_judge_prompt(W, [_item(1), _item(2, passages={URL: ["全文段落甲"]})])
        for s in ("用途1", "理由1", "說法1", "引句1", "摘要1含引句1", URL, "全文段落甲", "測試污泥"):
            self.assertIn(s, text)

    def test_manual_rules(self):
        from modules.m6_grounding.judge import SYSTEM_PROMPT
        for s in ("部分支持", "摘要找不到依據", "不修改", "不用自己的知識", "uncovered_sentences", "逐字抄"):
            self.assertIn(s, SYSTEM_PROMPT)

    def test_manual_caveat_and_analogy_rules(self):
        # 計畫 2026-11-12：提醒與但書不算未附證據、說法裡的但書不算進去、用途接受成分對得上的類比（大類不算）
        from modules.m6_grounding.judge import SYSTEM_PROMPT, ItemVerdict, EvidenceVerdict
        for s in ("提醒與但書", "標明推想", "要求後續確認或檢測", "限縮適用範圍", "對質疑的回應",
                  "事實的那一段仍然要有來源", "提醒與但書不列入", "說法裡的提醒與但書不必有原文支持",
                  "類比", "關鍵成分", "大類不算直接", "也不算支持"):
            self.assertIn(s, SYSTEM_PROMPT)
        # 事實的定義（看內容、不看語氣）：四種內容；加上「可能」仍是事實；標明推想的成分是但書、但不能當類比的依據；
        # 描述來源內容是事實
        for s in ("看內容、不看語氣", "事實＝", "廢棄物是什麼", "技術怎麼做", "能做成什麼", "來源寫了什麼",
                  "加上「可能」「或許」「多半」這類字眼的內容仍然是事實", "不能當第 3 點類比的依據",
                  "標明是推想的成分不能當依據", "「引用的資料講的是哪一種材料」是事實"):
            self.assertIn(s, SYSTEM_PROMPT)
        self.assertEqual(SYSTEM_PROMPT.count("事實＝"), 1)
        # 大類的定義：以廢棄物詳細說明為準；詳細說明本身是類別名稱時同名算直接；同一個來源製程但沒指明哪一種是大類
        for s in ("以廢棄物資料的「廢棄物詳細說明」為準", "詳細說明本身就是類別名稱時", "大類＝", "成分可以差很多",
                  "只依來源分的類別", "同一個來源製程、但沒有指明是哪一種廢棄物時，也是大類", "要像類比一樣有成分的依據才算支持"):
            self.assertIn(s, SYSTEM_PROMPT)
        self.assertEqual(SYSTEM_PROMPT.count("大類＝"), 1)
        # 「提醒與但書」只定義一次（第 2 點），其他規則引用它
        self.assertEqual(SYSTEM_PROMPT.count("提醒與但書＝"), 1)
        # 欄位說明也會進提示詞，要和手冊一致
        fields = ItemVerdict.model_fields
        self.assertIn("類比", fields["application"].description)
        self.assertIn("提醒與但書不列入", fields["uncovered_sentences"].description)
        self.assertIn("提醒與但書不算", EvidenceVerdict.model_fields["verdict"].description)

    def test_proposer_and_repair_manuals_allow_caveats_without_evidence(self):
        # ③ 的共用守則與會寫證據的角色手冊、⑥ 的修正手冊：提醒與但書可以寫在理由裡，不必附證據
        from modules.m3_tech_feasibility.prompts import system_prompt
        from modules.m6_grounding.repair import repair_agent
        for manual, role in (("tech_agent.md", "tech"), ("consultant.md", "consultant")):
            with self.subTest(manual=manual):
                text = system_prompt(manual, role=role)
                self.assertEqual(text.count("提醒與但書"), 2)          # 共用守則一次、角色手冊一次
                self.assertIn("不必附證據，也不必寫進證據的說法", text)
                self.assertEqual(text.count("加上「可能」也一樣"), 2)   # 共用守則一次、角色手冊一次
                self.assertEqual(text.count("接受質疑或撤回先前說法"), 2)   # 和 ⑥ 的四種提醒與但書一致
        from pathlib import Path
        import modules.m6_grounding as m6
        repair = (Path(m6.__file__).parent / "sop" / "repair.md").read_text(encoding="utf-8")
        self.assertIn("修正時保留、不要刪掉", repair)
        self.assertIn("接受質疑或撤回先前說法", repair)
        self.assertIn("加上「可能」也一樣要有證據", repair)


if __name__ == "__main__":
    unittest.main()
