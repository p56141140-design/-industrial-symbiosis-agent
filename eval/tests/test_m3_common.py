"""Unit tests for 模組 3 各角色共用的部分：輸入整理、提示詞、逐代碼評估、來源、重試、思考強度。
LLM 一律換成假回答（FunctionModel），辯論本身換成假的：No network calls, no LLM.

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_m3_common
"""
import unittest
from unittest.mock import patch

from tests._fakes import _ev, _out

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from core.contracts import (
    RequiredInfo,
    Source,
    TechCandidate,
    WasteRequiredInfo,
)
from modules.m3_tech_feasibility import node as m3
from modules.m3_tech_feasibility.agents import output_for, run_role, tech_agent
from modules.m3_tech_feasibility.config import settings
from modules.m3_tech_feasibility.prompts import NO_DATA, system_prompt, waste_block
from modules.m3_tech_feasibility.schemas import M3Deps, ProposalList, RunStats, WasteInput
from tools.web_search import SearchBudget, SearchHit, SearchLog

SRC = Source(source_type="placeholder", reference="測試假資料")


def _waste(code, process_code="370001", **desc):
    """一筆必要資訊；desc 是選填描述（description、process_name、composition、current_handling、properties）。"""
    fields = {"waste_code": code, "process_code": process_code, "quantity_note": "每月約 15 公噸", **desc}
    return WasteRequiredInfo(**fields, sources={f: [SRC] for f, v in fields.items() if v is not None})


def _state(*, facts=True, requirement=None):
    desc = {"description": "測試污泥", "process_name": "某製程之廢水處理程序"} if facts else {}
    state = {"required_info": RequiredInfo(wastes=[_waste("D-0902", **desc), _waste("D-0299", "220001")])}
    if requirement:
        state["requirement"] = requirement
    return state


def _proposals(n, prefix="用途"):
    return [{"tech_name": f"技術{i}", "application": f"{prefix}{i}", "replaced_material": f"原料{i}",
             "reason": f"理由{i}"} for i in range(n)]


def _candidate(app="用途0"):
    return TechCandidate(tech_name="t", application=app, replaced_material="不確定", reason="r",
                         sources=[Source(source_type="llm_inference", reference="推論")])


HITS = [SearchHit("政府報告", "https://www.moenv.gov.tw/r1", "這是政府文件的摘要內容"),
        SearchHit("部落格", "https://blog.example.com/x", "這是政府文件的摘要內容")]


async def fake_search(query):
    return HITS


def _deps(quota=2):
    return M3Deps(role="tech", budget=SearchBudget({"tech": quota}), log=SearchLog(), search=fake_search)


async def _run_tech(fn, deps=None, failures=None, model=None):
    """用 tech 角色（提案輪的輸出格式）跑一次 run_role。"""
    deps = deps or _deps()
    with tech_agent.override(model=model or FunctionModel(fn)):
        return await run_role(tech_agent, "p", deps, RunStats(), role="tech",
                              output_type=output_for("tech", ProposalList), failures=failures)


class RunStatsTests(unittest.TestCase):
    def test_role_input_and_output_tokens_accumulate_separately(self):
        from pydantic_ai.usage import RunUsage
        stats = RunStats()
        stats.add(RunUsage(requests=1, input_tokens=100, output_tokens=10), "m", 1.0, "tech")
        stats.add(RunUsage(requests=1, input_tokens=200, output_tokens=20), "m", 1.0, "tech")
        self.assertEqual(stats.role_input_tokens, {"tech": 300})
        self.assertEqual(stats.role_output_tokens, {"tech": 30})
        self.assertEqual(stats.role_tokens, {"tech": 330})      # 照舊＝兩者相加


class WasteInputTests(unittest.TestCase):
    def test_inputs_combine_required_info_and_m2_facts(self):
        d0902, d0299 = m3.waste_inputs(_state())
        self.assertEqual(d0902.description, "測試污泥")
        self.assertEqual(d0902.process_name, "某製程之廢水處理程序")      # ② 申報的名稱優先
        self.assertEqual(d0902.quantity_text, "每月約 15 公噸")
        self.assertEqual(d0299.process_name, "射出成型程序")              # ② 沒有時用代碼表的名稱
        self.assertIsNone(d0299.description)

    def test_quantity_note_reaches_m3(self):
        # 模組 1 問到的每月產生量（文字），③ 看得到
        info = RequiredInfo(wastes=[_waste("D-0902", quantity_note="每月約 3 噸")])
        [w] = m3.waste_inputs({"required_info": info})
        self.assertEqual(w.quantity_text, "每月約 3 噸")

    def test_process_name_falls_back_to_code_table(self):
        d0902, _ = m3.waste_inputs(_state(facts=False))
        self.assertEqual(d0902.process_name, "廢水處理程序")

    def test_two_processes_of_one_code_stay_separate(self):
        state = {"required_info": RequiredInfo(wastes=[
            _waste("D-0902", "370001", description="乙污泥", properties="含水率約 80%"),
            _waste("D-0902", "250022", description="甲污泥"),
        ])}
        first, second = m3.waste_inputs(state)
        self.assertEqual((first.process_code, first.description, first.properties), ("370001", "乙污泥", "含水率約 80%"))
        self.assertEqual((second.process_code, second.description), ("250022", "甲污泥"))


class DedupEvidenceTests(unittest.TestCase):
    def test_same_quote_for_two_claims_is_kept(self):
        # 同一段引句支持兩句不同說法：兩句都要留，⑥ 才會分別判斷（只看網址與引句會把第二句的證據丟掉）
        from modules.m3_tech_feasibility.schemas import Evidence, dedup_evidence
        a = Evidence(claim="主要成分為氟化鈣", url="https://a.gov.tw", quote="含 CaF2 80%，可作助熔劑")
        b = Evidence(claim="可用於煉鋼助熔劑", url="https://a.gov.tw", quote="含 CaF2 80%，可作助熔劑")
        self.assertEqual(dedup_evidence([a, b, a.model_copy()]), [a, b])


class PromptTests(unittest.TestCase):
    def test_system_prompt_is_common_rules_plus_own_manual(self):
        prompt = system_prompt("tech_agent.md", role="tech")
        self.assertIn("所有 agent 的共用守則", prompt)
        self.assertNotIn("{max_searches}", prompt)

    def test_no_gold_answers_leak_into_the_prompt(self):
        # 標準答案的用途字眼不可出現在提示詞
        for manual in ("waste_agent.md", "tech_agent.md", "consultant.md", "manager.md"):
            prompt = system_prompt(manual)
            for word in ("螢石", "助熔劑", "CLSM", "控制性低強度", "紅磚", "硫酸鋁", "粗氧化鋅", "氟化鈣"):
                with self.subTest(manual=manual, word=word):
                    self.assertNotIn(word, prompt)

    def test_search_quotas(self):
        self.assertEqual(settings.M3_SEARCH_QUOTAS, {"waste": 2, "tech": 2, "consultant": 2})

    def test_waste_block_lists_inputs_and_marks_missing(self):
        text = waste_block(WasteInput(waste_code="D-0902", waste_name="無機性污泥", description="測試污泥",
                                      process_code="370001", process_name="某製程之廢水處理程序"))
        self.assertIn("D-0902（無機性污泥）", text)
        self.assertIn("測試污泥", text)
        self.assertIn("370001 某製程之廢水處理程序", text)
        self.assertIn(f"成分與狀態：{NO_DATA}", text)
        self.assertIn(f"已知物化性質：{NO_DATA}", text)


class AssessTests(unittest.IsolatedAsyncioTestCase):
    """逐代碼評估：每個代碼跑一次辯論（這裡換成假的 run_debate）。"""

    async def test_results_per_code_keep_description(self):
        async def fake(w, stats, trace, search, grounding):
            return [_candidate(f"{w.waste_code}用途")]
        with patch.object(m3.debate, "run_debate", fake):
            result, _, errors, traces = await m3.assess(m3.waste_inputs(_state()))
        self.assertEqual(errors, [])
        self.assertEqual([r.waste_code for r in result.results], ["D-0902", "D-0299"])
        self.assertEqual(result.for_code("D-0902")[0].candidates[0].application, "D-0902用途")
        self.assertEqual(result.for_code("D-0902")[0].description, "測試污泥")
        self.assertEqual(len(traces), 2)

    async def test_failure_on_one_code_keeps_the_others(self):
        async def fake(w, stats, trace, search, grounding):
            if w.waste_code == "D-0902":
                raise RuntimeError("provider down")
            return [_candidate()]
        with patch.object(m3.debate, "run_debate", fake):
            result, _, errors, _ = await m3.assess(m3.waste_inputs(_state()))
        self.assertEqual(result.for_code("D-0902")[0].candidates, [])
        self.assertEqual(len(result.for_code("D-0299")[0].candidates), 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("D-0902（370001）", errors[0])          # 錯誤訊息寫出代碼與製程

    async def test_node_records_errors_in_work_order(self):
        async def fake(w, stats, trace, search, grounding):
            raise RuntimeError("provider down")
        state = {**_state(), "errors": ["之前的錯誤"]}
        with patch.object(m3.debate, "run_debate", fake), patch.object(m3, "PgCache", lambda: None):
            out = await m3.node(state)
        self.assertEqual(out["errors"][0], "之前的錯誤")
        self.assertEqual(len(out["errors"]), 3)               # 兩個代碼各一筆

    async def test_node_keeps_trace_per_code(self):
        # trace.json 用：每個代碼的辯論發言、搜尋紀錄、⑥ 檢查與失敗紀錄，加上這次的成本
        import json
        async def fake(w, stats, trace, search, grounding):
            trace.transcript.append({"round": 1, "role": "tech", "text": "{}"})
            return [_candidate()]
        with patch.object(m3.debate, "run_debate", fake), patch.object(m3, "PgCache", lambda: None):
            out = await m3.node({**_state(), "trace": {"m4": "舊的"}})
        self.assertEqual(out["trace"]["m4"], "舊的")
        codes = out["trace"]["m3"]["codes"]
        self.assertEqual([(c["waste_code"], c["process_code"]) for c in codes], [("D-0902", "370001"), ("D-0299", "220001")])
        self.assertEqual(codes[0]["transcript"][0]["role"], "tech")
        self.assertIn("records", codes[0]["log"])
        self.assertIn("requests", out["trace"]["m3"]["stats"])
        json.dumps(out["trace"], ensure_ascii=False)


class ToCandidateTests(unittest.TestCase):
    def test_to_candidate_keeps_quote_as_excerpt(self):
        from modules.m3_tech_feasibility.candidates import to_candidate
        from modules.m3_tech_feasibility.schemas import Evidence, ProposedTech
        from tools.web_search import SearchLog, SearchRecord
        kept = "https://www.moenv.gov.tw/r1"
        log = SearchLog(records=[SearchRecord("tech", "q", [kept])])
        p = ProposedTech(tech_name="t", application="a", replaced_material="不確定", reason="含氟高",
                         evidence=[Evidence(claim="含氟高", url=kept, quote="CaF2 含量 80%"),
                                   Evidence(claim="含氟高", url=kept, quote="CaF2 含量 80%"),
                                   Evidence(claim="x", url="https://編造.example", quote="y")])
        self.assertEqual(p.source_urls, [kept, "https://編造.example"])
        fallback = Source(source_type="llm_inference", reference="推論")
        c = to_candidate(p, log, fallback, grounding="通過")
        self.assertEqual([(s.reference, s.excerpt) for s in c.sources], [(kept, "CaF2 含量 80%")])
        self.assertEqual(c.grounding, "通過")
        self.assertIsNone(to_candidate(p, log, fallback).grounding)

    @staticmethod
    def _setup(evidence):
        from modules.m3_tech_feasibility.schemas import ProposedTech
        from tools.web_search import SearchLog, SearchRecord
        log = SearchLog(records=[SearchRecord("tech", "q", ["https://www.moenv.gov.tw/r1"])])
        p = ProposedTech(tech_name="t", application="a", replaced_material="不確定", reason="r", evidence=evidence)
        return p, log, Source(source_type="llm_inference", reference="推論")

    def test_checks_stay_aligned_when_evidence_dropped(self):
        # 第 2 條網址不是這一題搜到的 → 丟掉；第 1、3 條的判斷結果不能錯位（子專案 2 追加 Review Focus 4）
        from modules.m3_tech_feasibility.candidates import to_candidate
        from modules.m3_tech_feasibility.schemas import Evidence
        kept = "https://www.moenv.gov.tw/r1"
        p, log, fallback = self._setup([Evidence(claim="說法1", url=kept, quote="引句一"),
                                        Evidence(claim="說法2", url="https://編造.example", quote="引句二"),
                                        Evidence(claim="說法3", url=kept, quote="引句三")])
        c = to_candidate(p, log, fallback, "全文無法取得", ["支持", "不支持", "全文無法取得"], "支持")
        self.assertEqual([(s.claim, s.check) for s in c.sources], [("說法1", "支持"), ("說法3", "全文無法取得")])
        self.assertEqual(c.application_check, "支持")

    def test_one_source_per_claim(self):
        # 同網址同引句、支持不同的說法 → 各一筆來源
        from modules.m3_tech_feasibility.candidates import to_candidate
        from modules.m3_tech_feasibility.schemas import Evidence
        kept = "https://www.moenv.gov.tw/r1"
        p, log, fallback = self._setup([Evidence(claim="說法1", url=kept, quote="引句一"),
                                        Evidence(claim="說法2", url=kept, quote="引句一")])
        c = to_candidate(p, log, fallback)
        self.assertEqual([(s.claim, s.check) for s in c.sources], [("說法1", None), ("說法2", None)])
        self.assertIsNone(c.application_check)


class SearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_search_quota_per_role(self):
        def fn(messages, info: AgentInfo):
            if not any(p.part_kind == "tool-return" for m in messages for p in m.parts):
                return ModelResponse(parts=[ToolCallPart("web_search", {"query": f"查詢{i}"}) for i in range(4)])
            return _out(info, {"proposals": _proposals(1)})
        deps = _deps(quota=2)
        await _run_tech(fn, deps)
        self.assertEqual(deps.log.count("tech"), 2)


class RetryTests(unittest.IsolatedAsyncioTestCase):
    """短暫斷線時：每次重試前先等待（斷路器冷卻），同一模型最多試 3 次，不換家。"""

    async def test_waits_before_each_retry_up_to_three_attempts(self):
        from modules.m3_tech_feasibility import agents
        calls, waits = {"n": 0}, []

        def fn(messages, info: AgentInfo):
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("Connection error")
            return _out(info, {"proposals": _proposals(1)})

        async def fake_wait(sec):
            waits.append(sec)
        with patch.object(agents, "_wait", fake_wait), patch.object(settings, "M3_RETRY_WAIT_SEC", 7):
            await _run_tech(fn)
        self.assertEqual(settings.M3_LLM_ATTEMPTS, 3)
        self.assertEqual(calls["n"], 3)
        self.assertEqual(waits, [7, 7])                    # 第 2、3 次之前各等一次

    async def test_failures_recorded_even_when_retry_succeeds(self):
        # 退件單：每次失敗都記下角色、輪次、第幾次嘗試與錯誤訊息（重試成功也記，看得出模型穩不穩）
        from modules.m3_tech_feasibility import agents
        calls, failures = {"n": 0}, []

        def fn(messages, info: AgentInfo):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("暫時失敗")
            return _out(info, {"proposals": _proposals(1)})

        async def no_wait(sec):
            pass
        with patch.object(agents, "_wait", no_wait):
            await _run_tech(fn, failures=failures)
        [f] = failures
        self.assertEqual((f["round"], f["role"], f["attempt"]), (None, "tech", 1))
        self.assertIn("RuntimeError", f["error"])
        self.assertIn("暫時失敗", f["error"])

    async def test_all_attempts_failed_are_all_recorded(self):
        from modules.m3_tech_feasibility import agents
        failures = []

        def fn(messages, info: AgentInfo):
            raise RuntimeError("一直失敗")

        async def no_wait(sec):
            pass
        with patch.object(agents, "_wait", no_wait), self.assertRaises(RuntimeError):
            await _run_tech(fn, failures=failures)
        self.assertEqual([f["attempt"] for f in failures], [1, 2, 3])

    async def test_failed_attempt_refunds_searches(self):
        # 外層重試是全新的對話：前一次用掉的搜尋次數要還回來，重試時才查得到
        from modules.m3_tech_feasibility import agents
        attempt = {"n": 0}

        def fn(messages, info: AgentInfo):
            searched = any(p.part_kind == "tool-return" for m in messages for p in m.parts)
            if not searched:
                attempt["n"] += 1
                return ModelResponse(parts=[ToolCallPart("web_search", {"query": f"查詢{attempt['n']}-{i}"})
                                            for i in range(2)])
            if attempt["n"] == 1:
                raise RuntimeError("第 1 次執行失敗")
            return _out(info, {"proposals": _proposals(1)})

        async def no_wait(sec):
            pass
        deps = _deps(quota=2)
        with patch.object(agents, "_wait", no_wait):
            await _run_tech(fn, deps)
        # 沒有歸還的話，第 2 次執行的搜尋會因額度用完而沒有紀錄（只剩 2 筆）
        self.assertEqual([r.failed_attempt for r in deps.log.records], [True, True, False, False])

    def test_describe_includes_cause_and_is_capped(self):
        from modules.m3_tech_feasibility.agents import MAX_ERROR_CHARS, _describe
        try:
            try:
                raise ValueError("facts.0.item 不可空白")
            except ValueError as inner:
                raise RuntimeError("Exceeded maximum output retries (1)") from inner
        except RuntimeError as exc:
            text = _describe(exc)
        self.assertIn("RuntimeError", text)
        self.assertIn("facts.0.item 不可空白", text)            # 欄位驗證的細節在 __cause__
        self.assertEqual(MAX_ERROR_CHARS, 2000)
        self.assertLessEqual(len(_describe(RuntimeError("x" * 5000))), MAX_ERROR_CHARS)

    async def test_output_token_cap_and_timeout_are_sent(self):
        # OpenRouter 依單次最多可用的 token 預先保留額度；③ 的角色用自己的請求時間上限
        seen = {}

        def fn(messages, info: AgentInfo):
            seen.update(info.model_settings or {})
            return _out(info, {"proposals": _proposals(1)})
        await _run_tech(fn)
        self.assertEqual(seen.get("max_tokens"), settings.M3_MAX_OUTPUT_TOKENS)
        self.assertEqual(settings.M3_MAX_OUTPUT_TOKENS, 16384)
        self.assertEqual(seen.get("timeout"), settings.M3_REQUEST_TIMEOUT_SEC)
        self.assertEqual(settings.M3_REQUEST_TIMEOUT_SEC, 200)

    def test_consultant_gets_a_longer_time_limit(self):
        from modules.m3_tech_feasibility.agents import run_total_sec
        self.assertEqual(run_total_sec("consultant"), 300)
        self.assertEqual(run_total_sec("tech"), settings.M3_RUN_TOTAL_SEC)


class ThinkingTests(unittest.IsolatedAsyncioTestCase):
    """各角色的思考強度（pydantic-ai 的統一設定 thinking）；空字串＝不設定，用模型預設。
    pydantic-ai 會把 thinking 從 model_settings 移到 model_request_parameters.thinking，
    而且只在模型的 profile 支援思考時才保留（不支援就靜靜丟掉），所以假模型要宣告 supports_thinking。"""

    async def _thinking_sent(self, thinking: dict):
        seen = {}

        def fn(messages, info: AgentInfo):
            seen["thinking"] = info.model_request_parameters.thinking
            return _out(info, {"proposals": _proposals(1)})
        model = FunctionModel(fn, profile={"supports_thinking": True})
        with patch.object(settings, "M3_THINKING", thinking):
            await _run_tech(None, model=model)
        return seen["thinking"]

    async def test_role_with_level_sends_thinking(self):
        self.assertEqual(await self._thinking_sent({"tech": "high"}), "high")

    async def test_empty_level_sends_nothing(self):
        self.assertIsNone(await self._thinking_sent({"tech": ""}))

    def test_each_role_has_a_setting(self):
        self.assertEqual(settings.M3_THINKING, {"manager": "high", "tech": "medium", "consultant": "", "waste": ""})

    def test_new_claude_model_uses_adaptive_and_effort(self):
        # pydantic-ai 2.10.0 不認得 Opus 5.5，統一設定會被翻成 budget_tokens（400）；改為直接指定
        from modules.m3_tech_feasibility.agents import thinking_settings
        with patch.dict("modules.m3_tech_feasibility.agents.ROLE_MODELS", {"decider": "anthropic:claude-opus-5-5"}), \
                patch.object(settings, "M3_THINKING", {"decider": "high"}):
            self.assertEqual(thinking_settings("decider"),
                             {"anthropic_thinking": {"type": "adaptive"}, "anthropic_effort": "high"})

    def test_known_models_keep_unified_thinking(self):
        from modules.m3_tech_feasibility.agents import thinking_settings
        models = {"manager": "anthropic:claude-sonnet-5-5", "tech": "openai:gpt-6.1-sol"}
        with patch.dict("modules.m3_tech_feasibility.agents.ROLE_MODELS", models), \
                patch.object(settings, "M3_THINKING", {"manager": "high", "tech": "medium", "waste": ""}):
            self.assertEqual(thinking_settings("manager"), {"thinking": "high"})
            self.assertEqual(thinking_settings("tech"), {"thinking": "medium"})
            self.assertEqual(thinking_settings("waste"), {})

    async def test_new_claude_model_settings_are_sent(self):
        seen = {}

        def fn(messages, info: AgentInfo):
            seen.update(info.model_settings or {})
            seen["unified"] = info.model_request_parameters.thinking
            return _out(info, {"proposals": _proposals(1)})
        model = FunctionModel(fn, profile={"supports_thinking": True})
        with patch.object(settings, "M3_THINKING", {"tech": "high"}), \
                patch.dict("modules.m3_tech_feasibility.agents.ROLE_MODELS", {"tech": "anthropic:claude-opus-5-5"}):
            await _run_tech(None, model=model)
        self.assertEqual(seen.get("anthropic_thinking"), {"type": "adaptive"})
        self.assertEqual(seen.get("anthropic_effort"), "high")
        self.assertIsNone(seen["unified"])

    def test_invalid_level_rejected(self):
        from modules.m3_tech_feasibility.agents import thinking_for
        with patch.object(settings, "M3_THINKING", {"manager": "max"}):
            with self.assertRaises(ValueError):
                thinking_for("manager")

if __name__ == "__main__":
    unittest.main()
