"""Gradio 前端（frontend/gradio_app.py、gradio_render.py）：功能與 R Shiny 前端（frontend/app.R）一致。
後端用真的 orchestrator/api.py＋假回答（不呼叫 LLM、不連網）。"""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from tests._fakes import INDUSTRY, PROCESS, fake_models
from tests.test_api import make_app

from orchestrator import api

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"
sys.path.insert(0, str(FRONTEND))

import gradio_app  # noqa: E402
import gradio_render  # noqa: E402

RSCRIPT = shutil.which("Rscript") or next(
    (str(p) for p in Path("C:/Program Files/R").glob("R-*/bin/Rscript.exe")), None)


def _texts(ctl) -> list[str]:
    return [m["content"] for m in ctl.history if m["role"] == "assistant"]


class _Base(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = patch.object(api, "RESULTS_DIR", Path(tmp.name))
        p.start()
        self.addCleanup(p.stop)
        self.app = make_app()
        self.fakes = fake_models(scenario=2)
        self.fakes.__enter__()
        self.addCleanup(self.fakes.close)

    def controller(self, app=None) -> "gradio_app.Controller":
        transport = httpx.ASGITransport(app=app or self.app, raise_app_exceptions=False)   # 和真的伺服器一樣回 500
        return gradio_app.Controller("http://test", transport=transport)

    async def drain(self, gen):
        async for _ in gen:
            pass

    async def run_to_end(self, ctl):
        """開始 → 第一句話 → 一直回答（確認階段回「確認」）直到結束。"""
        ctl.start("u", "factory", "D-0299", INDUSTRY, PROCESS)
        await self.drain(ctl.send("想找再利用技術"))
        while ctl.status == "waiting_user":
            await self.drain(ctl.send("確認" if ctl.stage == "confirming" else "測試回答"))


class StartTests(_Base):
    def test_missing_fields_message(self):
        ctl = self.controller()
        notice = ctl.start("", "factory", "", INDUSTRY, "")
        self.assertEqual(notice, ("warning", "請先完成：使用者 ID、廢棄物代碼、製程別"))
        self.assertEqual(ctl.status, "idle")

    def test_start_prompts_first_sentence(self):
        ctl = self.controller()
        self.assertIsNone(ctl.start("u", "factory", "D-0299", INDUSTRY, PROCESS))
        self.assertEqual(ctl.status, "ready")
        self.assertEqual(ctl.progress_text, "等待您的第一句話")
        self.assertIn("請用一句話說明您想做什麼", _texts(ctl)[-1])
        self.assertEqual(ctl.start("u", "factory", "D-0299", INDUSTRY, PROCESS),
                         ("warning", "流程已開始；要重新開始請重新整理頁面。"))

    async def test_input_before_start(self):
        ctl = self.controller()
        await self.drain(ctl.send("你好"))
        self.assertEqual(_texts(ctl)[-1], "請先在左側選好廢棄物代碼、行業別與製程別，再按「開始」。")

    def test_role_labels(self):
        self.assertEqual(gradio_app.code_labels("reuse_org"), ("廢棄物產源的行業別", "廢棄物產源的製程別"))
        self.assertEqual(gradio_app.code_labels("factory"), ("行業別", "製程別"))


class FlowTests(_Base):
    async def test_full_flow(self):
        ctl = self.controller()
        await self.run_to_end(ctl)
        texts = _texts(ctl)
        self.assertEqual(ctl.status, "completed")
        self.assertEqual(ctl.progress_text, "流程完成")
        self.assertIn("▶ 已判斷情境", texts)
        self.assertTrue(any(t.startswith("判斷情境：找再利用技術（") for t in texts))
        self.assertTrue(any(t.startswith("**技術篩選結果**") for t in texts))
        self.assertTrue(any(t.startswith("**法規風險確認結果**") for t in texts))
        self.assertTrue(any(t.startswith("▶ 完成 ") and "（第 " in t for t in texts))
        self.assertTrue(any(t.startswith("▶ ") for t in texts))
        self.assertIn("再利用評估總結報告", texts[-1])     # 最後一則是總結報告
        self.assertEqual(ctl.report_state, "ready")
        pdf = await ctl.download_pdf(Path(tempfile.mkdtemp()))
        self.assertTrue(pdf.read_bytes().startswith(b"%PDF"))
        self.assertTrue(pdf.name.startswith("再利用評估總結報告-"))
        # 使用者自己的訊息也留在對話框
        self.assertEqual([m["content"] for m in ctl.history if m["role"] == "user"][0], "想找再利用技術")
        await self.drain(ctl.send("還有嗎"))
        self.assertEqual(_texts(ctl)[-1], "這次流程已結束；要重新開始請重新整理頁面。")

    async def test_waiting_progress_text(self):
        ctl = self.controller()
        ctl.start("u", "factory", "D-0299", INDUSTRY, PROCESS)
        await self.drain(ctl.send("想找再利用技術"))
        self.assertEqual(ctl.status, "waiting_user")
        self.assertEqual(ctl.progress_text, "需求訪談進行中")

    async def test_input_while_running(self):
        ctl = self.controller()
        ctl.start("u", "factory", "D-0299", INDUSTRY, PROCESS)
        ctl.status = "running"
        with patch.object(httpx.AsyncClient, "send", side_effect=AssertionError("不應發出請求")):
            await self.drain(ctl.send("再一句"))
        self.assertEqual(_texts(ctl)[-1], "系統正在處理上一個步驟，請稍候。")

    async def test_stream_without_final(self):
        def handler(request):
            body = 'event: status\ndata: {"kind": "start", "text": "需求訪談"}\n\n'
            return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})
        ctl = gradio_app.Controller("http://test", transport=httpx.MockTransport(handler))
        ctl.start("u", "factory", "D-0299", INDUSTRY, PROCESS)
        await self.drain(ctl.send("想找再利用技術"))
        self.assertEqual(_texts(ctl)[-1], "系統處理發生錯誤：後端串流未回傳最終結果")
        self.assertEqual(ctl.status, "ready")          # 還沒有工單：可以重新送出第一句話

    async def test_backend_error_detail(self):
        def handler(request):
            return httpx.Response(409, json={"detail": "這張工單正在處理中，請等目前的回覆完成"})
        ctl = gradio_app.Controller("http://test", transport=httpx.MockTransport(handler))
        ctl.start("u", "factory", "D-0299", INDUSTRY, PROCESS)
        await self.drain(ctl.send("想找再利用技術"))
        self.assertEqual(_texts(ctl)[-1], "系統處理發生錯誤：這張工單正在處理中，請等目前的回覆完成")
        self.assertEqual(ctl.status, "ready")

    async def test_report_failure_shows_retry(self):
        ctl = self.controller()
        with patch.object(api.report, "build_report", side_effect=RuntimeError("boom")):
            await self.run_to_end(ctl)
        self.assertEqual(ctl.report_state, "failed")
        self.assertEqual(_texts(ctl)[-1], "⚠️ 無法取得總結報告，請按左側的「重新取得總結報告」再試一次。")
        await ctl.show_report()
        self.assertEqual(ctl.report_state, "ready")

    async def test_pdf_failure_message(self):
        ctl = self.controller()
        await self.run_to_end(ctl)
        with patch.object(api.report, "to_pdf", side_effect=OSError("no font")), self.assertRaises(gradio_app.BackendError) as e:
            await ctl.download_pdf(Path(tempfile.mkdtemp()))
        self.assertIn("REPORT_FONT_PATH", str(e.exception))

    async def test_codes(self):
        ctl = self.controller()
        choices = await ctl.codes("waste")
        self.assertIn("D-0299", [v for _, v in choices])
        self.assertTrue(all(label.startswith(v) for label, v in choices))

    def test_build_app(self):
        import gradio as gr
        self.assertIsInstance(gradio_app.build_app("http://test"), gr.Blocks)


@unittest.skipIf(RSCRIPT is None, "沒有 Rscript")
class RenderParityTests(_Base):
    """同一份成果分別給 R 版（app.R）與 Python 版，輸出要一字不差。"""

    async def _station_results(self) -> list[tuple[str, dict]]:
        out = []
        for scenario in (1, 2, 3):
            with fake_models(scenario=scenario):
                ctl = self.controller(make_app())
                seen = []
                orig = gradio_app.Controller._on_progress

                def spy(self_, p, _seen=seen, _orig=orig):
                    if p.get("result") is not None and p.get("station") in gradio_render.STATION_MARKDOWN:
                        _seen.append((p["station"], p["result"]))
                    return _orig(self_, p)
                with patch.object(gradio_app.Controller, "_on_progress", spy):
                    await self.run_to_end(ctl)
                out += seen
        return out

    async def test_markdown_matches_shiny(self):
        cases = await self._station_results()
        self.assertTrue({s for s, _ in cases} >= {"m3", "m4", "m6"}, [s for s, _ in cases])
        # 邊界：欄位缺漏、換行、直線符號、沒有候選、有 issues
        cases += [
            ("m3", {"results": [{"waste_code": "D-0299", "candidates": []}]}),
            ("m3", {"results": [{"waste_code": "D-0902", "candidates": [
                {"tech_name": "a|b", "application": None, "reason": "第一行\n第二行", "grounding": "支持",
                 "grounding_reason": "原文相符"}]}]}),
            ("m3", {}),
            ("m4", {"findings": [{"tech_name": "燒結", "product_use": "磚", "verdict": "可行", "reasons": ["甲\n乙"],
                                  "authority": None, "applicable_item": "", "procedure": None, "effective": None}]}),
            ("m6", {"outcome": "部分通過", "summary": "1 項不支持", "issues": ["x 不支持", "y 改寫"]}),
            ("m6", {}),
        ]
        tmp = Path(tempfile.mkdtemp())
        (tmp / "in.json").write_text(json.dumps([{"station": s, "result": r} for s, r in cases], ensure_ascii=False),
                                     encoding="utf-8")
        script = tmp / "render.R"
        script.write_text(f"""
suppressMessages(source({json.dumps((FRONTEND / "app.R").as_posix())}, chdir = TRUE, encoding = "UTF-8"))
cases <- jsonlite::fromJSON({json.dumps((tmp / "in.json").as_posix())}, simplifyVector = FALSE)
out <- vapply(cases, function(c) STATION_MARKDOWN[[c$station]](c$result), "")
writeLines(jsonlite::toJSON(out, auto_unbox = FALSE), {json.dumps((tmp / "out.json").as_posix())}, useBytes = TRUE)
""", encoding="utf-8")
        subprocess.run([RSCRIPT, str(script)], check=True, capture_output=True, timeout=120)
        r_out = json.loads((tmp / "out.json").read_text(encoding="utf-8"))
        self.assertEqual(len(r_out), len(cases))
        for (station, result), expected in zip(cases, r_out):
            with self.subTest(station=station, result=str(result)[:80]):
                self.assertEqual(gradio_render.STATION_MARKDOWN[station](result), expected)


if __name__ == "__main__":
    unittest.main()
