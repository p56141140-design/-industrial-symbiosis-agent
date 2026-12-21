"""④ 法規檢查：查法規 wiki 的工具、檢查項目、引用只收讀過的原文、被 ⑥ 退回 1 次。
用 tempfile 建假 wiki；agent 換成假回答（FunctionModel），不呼叫真的 LLM。"""
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests._fakes import new_state

from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from core.contracts import CodeTechResult, ReusePlan, TechCandidate, TechFeasibilityResult
from modules.m4_regulation import node as m4
from modules.m4_regulation.agents import M4Deps, read_page, read_raw, regulation_agent
from modules.m4_regulation.config import settings
from modules.m4_regulation.wiki import Wiki

REF = "A法_原文#第3條"
# 假 agent 的輸出（引用另外給）
ANSWER = {"verdict": "未見明顯牴觸", "reasons": ["條文規定煤灰得作為水泥原料（A法第3條）。"], "questions": [],
          "authority": "經濟部", "applicable_item": "A法附表編號一：煤灰，用途限水泥原料", "procedure": "公告再利用，免申請許可",
          "effective": "已施行"}


def _wiki(root: Path) -> Wiki:
    (root / "laws").mkdir()
    (root / "raw").mkdir()
    (root / "log.md").write_text("煤灰 建置紀錄", encoding="utf-8")
    (root / "index.md").write_text("# 目錄\n- [[A法]] — 再利用", encoding="utf-8")
    (root / "laws" / "A法.md").write_text("# A法\n煤灰可再利用，見 [[A法_原文#第3條|第3條]]", encoding="utf-8")
    (root / "raw" / "A法_原文.md").write_text("# A法（原文）\n\n## 第一章 總則\n\n#### 第3條\n煤灰得作為水泥原料。\n\n#### 第4條\n其他。",
                                             encoding="utf-8")
    (root / "raw" / "A法_第3條附表_原文.md").write_text("## 編號一、煤灰\n\n### 再利用用途\n水泥原料。", encoding="utf-8")
    return Wiki(root)


def _candidate(name: str) -> TechCandidate:
    return TechCandidate.model_validate({
        "tech_name": name, "application": f"{name}產品", "replaced_material": "不確定", "reason": "測試",
        "sources": [{"source_type": "placeholder", "reference": "測試"}]})


def _state(scenario: int = 1) -> dict:
    state = new_state(codes=["D-0902", "D-1199"])
    state["scenario"] = scenario
    state["tech_feasibility"] = TechFeasibilityResult(results=[
        CodeTechResult(waste_code=c, process_code="220001", candidates=[_candidate("燒結"), _candidate("固化")])
        for c in ("D-0902", "D-1199")])
    state["reuse_plans"] = {"D-0902": ReusePlan(planned_tech="燒結", product_use="磚")}
    return state


def _scripted(cite_on: set[int], prompts: list[str]):
    """假 agent：第 n 次執行（從 1 起算）先讀 REF 原文，cite_on 內的那幾次在 cited_refs 列出 REF。"""
    def fn(messages, info: AgentInfo) -> ModelResponse:
        last = messages[-1]
        if not any(isinstance(p, ToolReturnPart) for p in last.parts):
            prompts.append(last.parts[-1].content)
            return ModelResponse(parts=[ToolCallPart("read_raw", {"ref": REF})])
        cite = [REF] if len(prompts) in cite_on else []
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            **ANSWER, "cited_refs": cite})])
    return fn


class WikiToolTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.wiki = _wiki(Path(self.dir.name))

    def tearDown(self):
        self.dir.cleanup()

    def test_wiki_tools(self):
        self.assertIn("[[A法]]", self.wiki.index())
        self.assertIn("煤灰可再利用", self.wiki.page("[[A法#第3條|顯示文字]]"))
        self.assertIsNone(self.wiki.page("A法_原文"))          # 原文只能用 read_raw 讀
        self.assertIsNone(self.wiki.page("log"))               # 維護用的建置紀錄不是頁面
        self.assertEqual(self.wiki.grep("煤灰"), ["A法：煤灰可再利用，見 [[A法_原文#第3條|第3條]]"])
        self.assertEqual(self.wiki.raw("[[A法_原文#第3條|第3條]]"), (REF, "煤灰得作為水泥原料。"))
        self.assertEqual(self.wiki.raw("A法#第3條")[0], REF)    # 缺 _原文 時自動補
        self.assertEqual(self.wiki.raw("A法_第3條附表_原文#編號一")[0], "A法_第3條附表_原文#編號一、煤灰")
        self.assertIsNone(self.wiki.raw("A法_原文#第9條"))
        self.assertEqual(self.wiki.raw("A法_第3條附表_原文#編號一")[1], "### 再利用用途\n水泥原料。")
        self.assertIsNone(self.wiki.raw("A法_原文#第一章 總則"))
        self.assertEqual(self.wiki.known_refs(), {REF, "A法_原文#第4條", "A法_第3條附表_原文#編號一、煤灰"})

    def test_missing_wiki_tools_say_not_found(self):
        wiki = Wiki(Path(self.dir.name) / "none")
        self.assertEqual(wiki.index(), "找不到法規 wiki")
        self.assertIsNone(wiki.page("A法"))
        self.assertEqual(wiki.grep("煤灰"), [])
        self.assertIsNone(wiki.raw(REF))
        self.assertEqual(wiki.known_refs(), set())

    def test_tool_limit(self):
        ctx = type("Ctx", (), {"deps": M4Deps(wiki=self.wiki)})()
        for _ in range(settings.M4_TOOL_LIMIT):
            self.assertNotIn("上限", asyncio.run(read_page(ctx, "A法")))
        self.assertIn("已達查閱上限", asyncio.run(read_raw(ctx, REF)))
        self.assertEqual(ctx.deps.read, {})


class QueryTests(unittest.TestCase):
    def test_queries_per_code_and_tech(self):
        qs = m4.queries(_state(1))
        self.assertEqual([(q.waste_code, q.tech_name, q.product_use) for q in qs], [
            ("D-0902", "燒結", "燒結產品"), ("D-0902", "固化", "固化產品"),
            ("D-1199", "燒結", "燒結產品"), ("D-1199", "固化", "固化產品")])

    def test_scenario3_queries_from_reuse_plans(self):
        qs = m4.queries(_state(3))
        self.assertEqual([(q.waste_code, q.tech_name, q.product_use) for q in qs], [("D-0902", "燒結", "磚")])


class NodeTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.wiki = _wiki(Path(self.dir.name))

    def tearDown(self):
        self.dir.cleanup()

    def _run(self, fn):
        with regulation_agent.override(model=FunctionModel(fn)), patch.object(m4, "get_wiki", return_value=self.wiki):
            return asyncio.run(m4.node(_state(3)))["regulation"].findings[0]

    def test_unread_citation_is_dropped(self):
        def fn(messages, info):
            if not any(isinstance(p, ToolReturnPart) for p in messages[-1].parts):
                return ModelResponse(parts=[ToolCallPart("read_raw", {"ref": REF})])
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
                **ANSWER, "cited_refs": [REF, "A法_原文#第4條"]})])
        f = self._run(fn)
        self.assertEqual([s.reference for s in f.sources], [REF])
        self.assertEqual(f.sources[0].excerpt, "煤灰得作為水泥原料。")
        self.assertEqual(f.grounding, "通過")

    def test_agent_failure_reason_is_reported(self):
        def boom(messages, info):
            raise RuntimeError("down")
        f = self._run(boom)
        self.assertEqual((f.verdict, f.grounding), ("依據不足", "沒有來源支持"))
        self.assertIn("法規檢查失敗", f.grounding_reason)
        self.assertIn("法規檢查失敗", f.reasons[0])
        self.assertEqual((f.authority, f.procedure, f.effective, f.questions), ("未查到", "未查到", "未查到", []))

    def test_fields_carried_to_finding(self):
        f = self._run(_scripted({1}, []))
        self.assertEqual(f.reasons, ANSWER["reasons"])
        self.assertEqual((f.authority, f.applicable_item, f.procedure, f.effective),
                         (ANSWER["authority"], ANSWER["applicable_item"], ANSWER["procedure"], ANSWER["effective"]))

    def test_prompt_states_role(self):
        for role, text in (("factory", "使用者角色：工廠（廢棄物產源）"), ("reuse_org", "使用者角色：再利用機構")):
            [q, *_] = m4.queries({**_state(3), "user_role": role})
            with self.subTest(role=role):
                self.assertEqual(q.user_role, role)
                self.assertIn(text, m4._prompt(q, None))

    def test_prompt_has_today(self):
        from datetime import date
        prompts: list[str] = []
        self._run(_scripted({1}, prompts))
        self.assertIn(f"今天日期：{date.today().isoformat()}", prompts[0])

    def test_return_once_with_reason(self):
        prompts: list[str] = []
        f = self._run(_scripted({2}, prompts))
        self.assertEqual(f.grounding, "退回後通過")
        self.assertIn("沒有引用任何法規條文", prompts[1])

        prompts.clear()
        f = self._run(_scripted(set(), prompts))
        self.assertEqual(f.grounding, "沒有來源支持")
        self.assertIn("沒有引用任何法規條文", f.grounding_reason)
        self.assertEqual(len(prompts), 2)                    # 只重跑 1 次

    def test_trace_keeps_each_attempt_conversation(self):
        # trace.json 用：每一項每次檢查的完整對話（提示詞、工具呼叫與回傳、輸出）、讀過的原文、退回的理由
        with regulation_agent.override(model=FunctionModel(_scripted({2}, []))), \
                patch.object(m4, "get_wiki", return_value=self.wiki):
            out = asyncio.run(m4.node({**_state(3), "trace": {"m3": "舊的"}}))
        self.assertEqual(out["trace"]["m3"], "舊的")              # 不蓋掉其他站的紀錄
        [item] = out["trace"]["m4"]
        self.assertEqual(item["tech_name"], "燒結")
        first, second = item["attempts"]
        self.assertIsNone(first["reason"])
        self.assertIn("沒有引用任何法規條文", second["reason"])
        kinds = [m["kind"] for m in second["messages"]]
        self.assertEqual(kinds[0], "request")
        self.assertIn("response", kinds)
        self.assertEqual(second["read"], [REF])
        json.dumps(out["trace"], ensure_ascii=False)          # 可以直接寫成 JSON

    def test_trace_records_agent_failure(self):
        def boom(messages, info):
            raise RuntimeError("down")
        with regulation_agent.override(model=FunctionModel(boom)), patch.object(m4, "get_wiki", return_value=self.wiki):
            out = asyncio.run(m4.node(_state(3)))
        attempts = out["trace"]["m4"][0]["attempts"]
        self.assertEqual(len(attempts), 2)
        self.assertIn("RuntimeError", attempts[0]["error"])
        self.assertEqual(attempts[0]["messages"], [])


if __name__ == "__main__":
    unittest.main()
