"""orchestrator/api.py：唯一窗口——開工單、回覆暫停中的流程、查詢狀態、SSE 事件。
graph 用記憶體存檔、LLM 換成假回答：No network calls, no LLM, no server.
"""
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from tests._fakes import INDUSTRY, PROCESS, fake_models

import httpx
from fastapi import FastAPI

from orchestrator import api
from orchestrator.graph import build_graph


def make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(api.router)
    app.state.graph = build_graph()
    return app


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events


BASE = {"user_id": "u", "question": "想找再利用技術", "selected_codes": ["D-0299"],
        "industry_code": INDUSTRY, "process_code": PROCESS}


class ApiTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=make_app()), base_url="http://test")
        # 流程完成時寫的 result.json 改寫到暫存資料夾，不碰真的 outputs/
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.results_dir = Path(tmp.name)
        patcher = patch.object(api, "RESULTS_DIR", self.results_dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.fakes = fake_models(scenario=2)
        self.fakes.__enter__()
        self.addCleanup(self.fakes.close)

    async def asyncTearDown(self):
        await self.client.aclose()

    def written_results(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.results_dir.glob("*/result.json"))]

    async def post_sse(self, url: str, **kwargs) -> tuple[list[tuple[str, dict]], dict]:
        resp = await self.client.post(url, **kwargs)
        self.assertEqual(resp.status_code, 200, resp.text)
        events = parse_sse(resp.text)
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-2][0], "final")
        return events, events[-2][1]

    async def start(self, **change):
        return await self.post_sse("/api/pipeline/run", json={**BASE, **change})

    async def reply(self, run_id: str, text: str):
        return await self.post_sse(f"/api/pipeline/runs/{run_id}/input", json={"text": text})

    async def run_to_end(self, **change):
        """開工單後一直回答，確認階段回「確認」，直到流程結束；回傳（所有事件, 最後的 final）。"""
        events, final = await self.start(**change)
        all_events = list(events)
        while final["status"] == "waiting_user":
            text = "確認" if final["prompt"]["stage"] == "confirming" else "測試回答"
            events, final = await self.reply(final["run_id"], text)
            all_events += events
        return all_events, final


class StartRunTests(ApiTestCase):
    async def test_first_prompt_is_the_first_question(self):
        events, final = await self.start()
        self.assertEqual(final["status"], "waiting_user")
        self.assertIn("D-0299", final["prompt"]["reply"])
        self.assertEqual(final["result"]["scenario"], 2)

    async def test_completed_run_writes_result_json(self):
        _, final = await self.run_to_end()
        self.assertEqual(final["status"], "completed")
        [result] = self.written_results()
        self.assertEqual(result["selected_codes"], ["D-0299"])
        self.assertEqual(result["process_code"], PROCESS)
        self.assertIn("tech_feasibility", result)
        self.assertEqual(result["user_role"], "factory")
        self.assertNotIn("trace", result)                      # 過程紀錄另存，不放進成果
        [trace_file] = self.results_dir.glob("*/trace.json")
        trace = json.loads(trace_file.read_text(encoding="utf-8"))
        self.assertEqual(set(trace), {"m3", "m4"})

    async def test_progress_has_step_and_total(self):
        events, _ = await self.run_to_end()
        progress = {e["station"]: e for name, e in events if name == "progress"}
        self.assertEqual((progress["route"]["step"], progress["route"]["total"]), (0, 4))
        self.assertEqual((progress["m3"]["step"], progress["m3"]["total"]), (2, 4))
        self.assertEqual(progress["m6"]["step"], 4)
        # ① 每一輪都會回傳，但只有訪談結束時才送「完成 ①」
        self.assertEqual(sum(1 for name, e in events if name == "progress" and e["station"] == "m1"), 1)

    async def test_status_events_and_station_results(self):
        events, _ = await self.run_to_end()
        starts = [e["text"] for name, e in events if name == "status" and e["kind"] == "start"]
        self.assertIn("目前進行技術篩選（約需數分鐘，請稍候）", starts)
        self.assertIn("目前進行法規風險確認（約需數分鐘，請稍候）", starts)
        self.assertLess(starts.index("目前進行技術篩選（約需數分鐘，請稍候）"), starts.index("目前進行法規風險確認（約需數分鐘，請稍候）"))
        steps = [e["text"] for name, e in events if name == "status" and e["kind"] == "step"]
        self.assertIn("整理廢棄物資料", steps)
        progress = {e["station"]: e for name, e in events if name == "progress"}
        self.assertEqual(progress["m3"]["label"], "技術確定")
        self.assertIn("results", progress["m3"]["result"])
        self.assertIn("findings", progress["m4"]["result"])
        self.assertIn("wastes", progress["m1"]["result"])
        self.assertIn("outcome", progress["m6"]["result"])
        self.assertIsNone(progress["route"]["result"])
        # 每站「目前進行」在該站完成之前送出
        order = [(name, e.get("text") or e.get("station")) for name, e in events if name in ("status", "progress")]
        self.assertLess(order.index(("status", "目前進行技術篩選（約需數分鐘，請稍候）")), order.index(("progress", "m3")))

    async def test_clarify_sends_m4_progress_once_after_recheck(self):
        from pydantic_ai.models.function import FunctionModel

        from modules.m4_regulation.agents import question_agent, regulation_agent
        from tests.test_m4_clarify import FakeM4, _merge
        fake = FakeM4(["問題甲？"])
        with regulation_agent.override(model=FunctionModel(fake.__call__)), question_agent.override(model=_merge([])):
            events, final = await self.run_to_end()
        self.assertEqual(final["status"], "completed")
        prompts = [e["prompt"] for name, e in events if name == "final" and e.get("prompt")]
        self.assertIn("法規風險確認需要釐清（第 1／1 題）：問題甲？", [p["reply"] for p in prompts])
        m4 = [e for name, e in events if name == "progress" and e["station"] == "m4"]
        self.assertEqual(len(m4), 1)
        self.assertEqual(m4[0]["result"]["findings"][0]["reasons"], ["重新判斷"])
        [written] = self.written_results()
        self.assertEqual(written["m4_clarify"]["questions"], ["問題甲？"])
        self.assertEqual(written["m4_clarify"]["answers"], ["測試回答"])
        self.assertEqual(written["m4_clarify"]["first"]["findings"][0]["reasons"], ["第一次判斷"])
        self.assertNotIn("m4_clarify", final["result"])                 # 只存檔，不送前端

    async def test_two_rounds_send_m4_progress_once(self):
        from pydantic_ai.models.function import FunctionModel

        from modules.m4_regulation.agents import question_agent, regulation_agent
        from tests.test_m4_rounds import Staged, _echo_merge
        fake = Staged(["問題甲？"], ["問題乙？"])
        with regulation_agent.override(model=FunctionModel(fake.__call__)), \
                question_agent.override(model=FunctionModel(_echo_merge)):
            events, final = await self.run_to_end()
        self.assertEqual(final["status"], "completed")
        m4 = [e for name, e in events if name == "progress" and e["station"] == "m4"]
        self.assertEqual(len(m4), 1)
        self.assertEqual(m4[0]["result"]["findings"][0]["reasons"], ["第2輪重新判斷"])

    async def test_report_after_completion(self):
        events, final = await self.start()
        self.assertEqual(final["status"], "waiting_user")
        resp = await self.client.get(f"/api/pipeline/runs/{final['run_id']}/report")
        self.assertEqual(resp.status_code, 409)                          # 流程還沒完成
        _, final = await self.run_to_end()
        resp = await self.client.get(f"/api/pipeline/runs/{final['run_id']}/report")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("## 一、訪談整理", resp.json()["markdown"])
        self.assertIn(f"完成日期：{date.today().isoformat()}", resp.json()["markdown"])
        resp = await self.client.get(f"/api/pipeline/runs/{final['run_id']}/report.pdf")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-type"], "application/pdf")
        self.assertTrue(resp.content.startswith(b"%PDF"))
        self.assertIn("attachment", resp.headers["content-disposition"])

    async def test_run_requires_question(self):
        for change in ({"question": ""}, {"selected_codes": []}, {"process_code": "12"},
                       {"selected_codes": ["D-0299", "R-0201"]}, {"user_role": "processor"}):
            with self.subTest(change=change):
                resp = await self.client.post("/api/pipeline/run", json={**BASE, **change})
                self.assertEqual(resp.status_code, 422)

    async def test_unknown_codes_422(self):
        for change in ({"selected_codes": ["X-9999"]}, {"industry_code": "nope"}, {"process_code": "999998"}):
            with self.subTest(change=change):
                resp = await self.client.post("/api/pipeline/run", json={**BASE, **change})
                self.assertEqual(resp.status_code, 422)


class InputErrorTests(ApiTestCase):
    async def test_unknown_run_is_404(self):
        self.assertEqual((await self.client.get("/api/pipeline/runs/nope")).status_code, 404)
        self.assertEqual((await self.client.get("/api/pipeline/runs/nope/report")).status_code, 404)
        resp = await self.client.post("/api/pipeline/runs/nope/input", json={"text": "hi"})
        self.assertEqual(resp.status_code, 404)

    async def test_reply_to_completed_run_is_409(self):
        _, final = await self.run_to_end()
        resp = await self.client.post(f"/api/pipeline/runs/{final['run_id']}/input", json={"text": "hi"})
        self.assertEqual(resp.status_code, 409)

    async def test_process_codes_are_six_digit_strings(self):
        resp = await self.client.get("/api/reference/process_codes")
        self.assertEqual(resp.status_code, 200)
        codes = {c["code"]: c["name"] for c in resp.json()}
        self.assertEqual(codes["220001"], "射出成型程序")
        self.assertEqual(codes["080999"], "其他食品製造程序")

    async def test_empty_reply_is_422(self):
        _, final = await self.start()
        resp = await self.client.post(f"/api/pipeline/runs/{final['run_id']}/input", json={"text": ""})
        self.assertEqual(resp.status_code, 422)

    async def test_reply_while_run_is_processing_is_409(self):
        _, final = await self.start()
        run_id = final["run_id"]
        api._running.add(run_id)
        try:
            resp = await self.client.post(f"/api/pipeline/runs/{run_id}/input", json={"text": "hi"})
            self.assertEqual(resp.status_code, 409)
            self.assertEqual((await self.client.get(f"/api/pipeline/runs/{run_id}")).json()["status"], "running")
        finally:
            api._running.discard(run_id)


class ReferenceTests(ApiTestCase):
    async def test_waste_codes(self):
        resp = await self.client.get("/api/reference/waste_codes")
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(all("code" in w for w in resp.json()))

    async def test_industry_codes_endpoint(self):
        codes = {c["code"]: c["name"] for c in (await self.client.get("/api/reference/industry_codes")).json()}
        self.assertEqual(codes[INDUSTRY], "不明廢棄物棄置場")


if __name__ == "__main__":
    unittest.main()


KEY_HEADERS = {"X-OpenRouter-Key": "sk-or-v1-TESTKEY123", "X-Tavily-Key": "tvly-TESTKEY456"}


class UserKeyTests(ApiTestCase):
    """使用者自帶金鑰：每次請求帶標頭、只放在這次請求期間，不存進工單與紀錄。"""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        from core.config import settings
        p = patch.object(settings, "REQUIRE_USER_KEYS", True)
        p.start()
        self.addCleanup(p.stop)
        # 保險：真的連網（OpenRouter、Tavily）一律擋下；測試用的 ASGITransport 不受影響
        async def _blocked(transport, request):
            raise RuntimeError(f"network blocked in tests: {request.url.host}")
        n = patch("httpx.AsyncHTTPTransport.handle_async_request", _blocked)
        n.start()
        self.addCleanup(n.stop)

    async def test_missing_key_rejected(self):
        env = {"OPENROUTER_API_KEY": "sk-or-v1-SERVER", "TAVILY_API_KEY": "tvly-SERVER"}
        with patch.dict("os.environ", env), patch.object(api, "new_pipeline_state") as new_state:
            for headers in ({}, {"X-OpenRouter-Key": "sk-or-v1-x"}, {"X-Tavily-Key": "tvly-x"}):
                with self.subTest(headers=headers):
                    resp = await self.client.post("/api/pipeline/run", json=BASE, headers=headers)
                    self.assertEqual(resp.status_code, 401, resp.text)
            new_state.assert_not_called()

    async def test_input_requires_key(self):
        events, final = await self.post_sse("/api/pipeline/run", json=BASE, headers=KEY_HEADERS)
        self.assertEqual(final["status"], "waiting_user")
        resp = await self.client.post(f"/api/pipeline/runs/{final['run_id']}/input", json={"text": "x"})
        self.assertEqual(resp.status_code, 401, resp.text)

    async def test_key_not_persisted(self):
        from pydantic_ai.models.function import FunctionModel
        from core import user_keys
        from orchestrator.route_agent import route_agent
        from tests._fakes import make_fake_route
        seen = []
        inner = make_fake_route(2)

        def recording_route(messages, info):
            seen.append(user_keys.openrouter_key())
            return inner(messages, info)

        with route_agent.override(model=FunctionModel(recording_route)), \
                self.assertLogs(level="DEBUG") as logs:
            events, final = await self.post_sse("/api/pipeline/run", json=BASE, headers=KEY_HEADERS)
            while final["status"] == "waiting_user":
                text = "確認" if final["prompt"]["stage"] == "confirming" else "測試回答"
                events, final = await self.post_sse(f"/api/pipeline/runs/{final['run_id']}/input",
                                                    json={"text": text}, headers=KEY_HEADERS)
            import logging
            logging.getLogger("probe").debug("end")   # assertLogs 至少要一筆
        self.assertEqual(final["status"], "completed")
        self.assertEqual(seen, ["sk-or-v1-TESTKEY123"])   # 流程裡的 agent 拿得到這次請求的金鑰
        snapshot = await self.client._transport.app.state.graph.aget_state(
            {"configurable": {"thread_id": final["run_id"]}})
        stored = [json.dumps(snapshot.values, ensure_ascii=False, default=str), "\n".join(logs.output)]
        stored += [p.read_text(encoding="utf-8") for p in self.results_dir.rglob("*.json")]
        self.assertTrue(any(p.name == "trace.json" for p in self.results_dir.rglob("*.json")))
        for text in stored:
            for key in KEY_HEADERS.values():
                self.assertNotIn(key, text)
