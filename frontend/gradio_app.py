"""Gradio 前端（Colab 版）：功能與 R Shiny 前端（frontend/app.R）一致，全部在對話框中進行。

- 側欄選使用者角色、一個廢棄物代碼、行業別、製程別，按「開始」；第一句話送出後才開工單，後端 route agent 依此判斷情境
- 和 Shiny 一樣只透過後端 orchestrator/api.py 溝通（SSE）：status、progress、final、done
- 每則訊息、提示與錯誤的文字都和 app.R 相同；每站成果的 markdown 在 gradio_render.py（由 app.R 移植）
- 金鑰不經過前端：Colab 版由筆記本設定在後端的環境變數（本機模式）

流程控制寫在 Controller（不依賴 Gradio，單元測試直接呼叫）；build_app() 只負責把它接到畫面上。
執行：python frontend/gradio_app.py（BACKEND_URL 預設 http://localhost:8000）
"""
import json
import logging
import os
import tempfile
from contextlib import aclosing
from datetime import date
from pathlib import Path

import httpx

from gradio_render import SCENARIO_TEXT, STATION_MARKDOWN

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
FIRST_SENTENCE = "請用一句話說明您想做什麼，例如：「我想找這個廢棄物可以再利用的技術」或「我們評估用某技術，不確定法規風險」。"


class BackendError(Exception):
    """後端回錯誤（取它的 detail）或連不上。"""


def code_labels(role: str) -> tuple[str, str]:
    # 再利用機構填的是廢棄物產源的行業別、製程別（附表依廢棄物來源判斷）
    source = "廢棄物產源的" if role == "reuse_org" else ""
    return source + "行業別", source + "製程別"


def _detail(resp: httpx.Response) -> str:
    try:
        detail = resp.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return detail if isinstance(detail, str) else f"HTTP {resp.status_code}"


class Controller:
    """一個瀏覽器分頁的流程狀態：idle（還沒按開始）→ ready（等第一句話）→ running →
    waiting_user（後端暫停等回答）→ completed／failed。一個頁面只跑一張工單（同 Shiny）。"""

    def __init__(self, backend_url: str = BACKEND_URL, transport: httpx.AsyncBaseTransport | None = None):
        self.backend_url = backend_url.rstrip("/")
        self._transport = transport
        self.status = "idle"
        self.run_id: str | None = None
        self.stage: str | None = None         # 等待回答時是哪個階段（confirming＝確認整理內容）
        self.progress_text = "尚未開始"
        self.report_state = "none"            # none → ready（可下載 PDF）；取不到時 failed（出現「重新取得」）
        self.history: list[dict] = []
        self.form: dict = {}

    # -- 後端呼叫 --
    def _client(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.backend_url, transport=self._transport, timeout=timeout)

    async def _get(self, path: str, timeout: float) -> httpx.Response:
        try:
            async with self._client(timeout) as c:
                resp = await c.get(path)
        except httpx.HTTPError as e:
            raise BackendError(str(e) or type(e).__name__) from e
        if resp.status_code >= 400:
            raise BackendError(_detail(resp))
        return resp

    async def codes(self, kind: str) -> list[tuple[str, str]]:
        """側欄選單：（「代碼 名稱」, 代碼）。"""
        rows = (await self._get(f"/api/reference/{kind}_codes", 30)).json()
        return [(f"{r['code']} {r.get('name') or ''}", str(r["code"])) for r in rows]

    # -- 對話框 --
    def say(self, text: str, role: str = "assistant") -> None:
        self.history.append({"role": role, "content": text})

    def start(self, user_id, role, waste_code, industry_code, process_code) -> tuple[str, str] | None:
        """按「開始」；有問題時回傳（等級, 提示文字），畫面用跳出通知顯示。"""
        missing = [name for name, v in (("使用者 ID", (user_id or "").strip()), ("廢棄物代碼", waste_code),
                                        ("行業別", industry_code), ("製程別", process_code)) if not v]
        if missing:
            return "warning", "請先完成：" + "、".join(missing)
        if self.status != "idle":
            return "warning", "流程已開始；要重新開始請重新整理頁面。"
        self.form = {"user_id": user_id.strip(), "selected_codes": [waste_code], "industry_code": industry_code,
                     "process_code": process_code, "user_role": role}
        self.status = "ready"
        self.progress_text = "等待您的第一句話"
        self.say(FIRST_SENTENCE)
        return None

    async def send(self, text: str):
        """使用者送出一句話；每多一則訊息或進度就 yield 一次，畫面跟著更新。"""
        self.say(text, role="user")
        yield
        status = self.status
        if status in ("ready", "waiting_user"):
            path, body = (("/api/pipeline/run", {**self.form, "question": text}) if status == "ready"
                          else (f"/api/pipeline/runs/{self.run_id}/input", {"text": text}))
            # aclosing：畫面中途取消（例如瀏覽器斷線）時也會結束 _call，讓它把狀態從 running 還原
            async with aclosing(self._call(path, body)) as events:
                async for _ in events:
                    yield
        elif status == "running":
            self.say("系統正在處理上一個步驟，請稍候。")
        elif status == "idle":
            self.say("請先在左側選好廢棄物代碼、行業別與製程別，再按「開始」。")
        else:
            self.say("這次流程已結束；要重新開始請重新整理頁面。")
        yield

    async def _call(self, path: str, body: dict):
        # 檢查狀態到這裡之間沒有 await，同一個分頁不會同時送出兩個請求
        self.status = "running"
        try:
            async with aclosing(self._call_backend(path, body)) as events:
                async for _ in events:
                    yield
        except Exception as e:
            # 非預期的錯誤（例如成果格式不對）：說明原因，不讓這個分頁卡在處理中
            logging.exception("gradio frontend: backend call failed (%s)", path)
            self.say("系統處理發生錯誤： " + (str(e) or type(e).__name__))
        finally:
            # 沒拿到結果（出錯、被取消）時同 Shiny：還沒有工單回到 ready，否則繼續等回答
            if self.status == "running":
                self.status = "ready" if self.run_id is None else "waiting_user"

    async def _call_backend(self, path: str, body: dict):
        final = None
        try:
            async with self._client(3600) as c, c.stream("POST", path, json=body) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    raise BackendError(_detail(resp))
                event = data = None
                try:
                    async for line in resp.aiter_lines():
                        if line.startswith("event: "):
                            event = line[7:]
                        elif line.startswith("data: "):
                            data = line[6:]
                        elif line == "" and event:
                            if event == "done":
                                break
                            try:
                                payload = json.loads(data or "{}")
                            except ValueError:
                                payload = None
                            if payload is not None:
                                if event == "final":
                                    final = payload
                                else:
                                    self._on_event(event, payload)
                                    yield
                            event = data = None
                except httpx.HTTPError:
                    # 同 Shiny：讀取中斷視為串流結束，已收到的 final 照常處理
                    logging.warning("gradio frontend: stream interrupted (%s)", path)
        except (BackendError, httpx.HTTPError) as e:
            # 連不上或後端回錯誤（R 的 paste() 在冒號後加空格，文字保持一致）
            self.say("系統處理發生錯誤： " + (str(e) or type(e).__name__))
            return
        async for _ in self._finish(final):
            yield

    def _on_event(self, kind: str, p: dict) -> None:
        if kind == "status":
            self.say(("▶ " if p.get("kind") == "start" else "　· ") + str(p.get("text", "")))
            self.progress_text = str(p.get("text", ""))
        elif kind == "progress":
            self._on_progress(p)

    def _on_progress(self, p: dict) -> None:
        if p.get("station") == "route":
            self.say("▶ 已判斷情境")
            return
        render = STATION_MARKDOWN.get(p.get("station"))
        if render and p.get("result") is not None:
            self.say(render(p["result"]))
        line = f"▶ 完成 {p.get('step')} {p.get('label')}（第 {p.get('step')}／{p.get('total')} 站）"
        self.say(line)
        self.progress_text = line

    async def _finish(self, final: dict | None):
        if final is None:
            self.say("系統處理發生錯誤：後端串流未回傳最終結果")
            self.status = "ready" if self.run_id is None else "waiting_user"
            return
        first = self.run_id is None
        self.run_id = final.get("run_id")
        self.status = final.get("status") or "failed"
        res = final.get("result") or {}
        if first and res.get("scenario") is not None:
            self.say(f"判斷情境：{SCENARIO_TEXT.get(str(res['scenario']), '')}（{res.get('route_reason') or ''}）")
        if self.status == "failed":
            self.say("系統處理發生錯誤： " + (final.get("error") or "未知錯誤"))
        elif self.status == "completed":
            self.progress_text = "流程完成"
            if res.get("errors"):
                self.say("⚠️ " + "；".join(str(e) for e in res["errors"]))
            yield
            await self.show_report()
        else:
            prompt = final.get("prompt") or {}
            self.stage = prompt.get("stage")
            self.progress_text = ("法規風險確認：請回答釐清問題" if prompt.get("phase") == "clarify"
                                  else "需求訪談：請確認整理內容" if self.stage == "confirming" else "需求訪談進行中")
            self.say(prompt.get("reply") or "")
        yield

    # -- 總結報告 --
    async def show_report(self) -> None:
        try:
            md = (await self._get(f"/api/pipeline/runs/{self.run_id}/report", 60)).json()["markdown"]
        except (BackendError, ValueError, KeyError):
            self.report_state = "failed"
            self.say("⚠️ 無法取得總結報告，請按左側的「重新取得總結報告」再試一次。")
            return
        self.say(md)
        self.report_state = "ready"

    async def download_pdf(self, folder: Path) -> Path:
        resp = await self._get(f"/api/pipeline/runs/{self.run_id}/report.pdf", 120)
        path = Path(folder) / f"再利用評估總結報告-{date.today()}.pdf"
        path.write_bytes(resp.content)
        return path


def build_app(backend_url: str = BACKEND_URL, transport: httpx.AsyncBaseTransport | None = None):
    import gradio as gr

    sessions: dict[str, Controller] = {}

    def ctl_for(request: gr.Request) -> Controller:
        key = request.session_hash if request else "-"
        if key not in sessions:
            sessions[key] = Controller(backend_url, transport)
        return sessions[key]

    def notify(notice):
        if notice:
            (gr.Warning if notice[0] == "warning" else gr.Info)(notice[1])

    def view(ctl: Controller, clear: bool = False):
        """依目前狀態更新畫面：對話框、進度文字、輸入框（clear＝清空剛送出的文字）、報告按鈕。"""
        placeholder = "請輸入回應" if ctl.status != "idle" else "請先在左側選好廢棄物與製程，按「開始」"
        box_update = gr.update(placeholder=placeholder, value="") if clear else gr.update(placeholder=placeholder)
        return (list(ctl.history), ctl.progress_text, box_update,
                gr.update(visible=ctl.report_state == "ready"), gr.update(visible=ctl.report_state == "failed"))

    with gr.Blocks(title="產業共生機會辨識") as demo:
        gr.Markdown("## 產業共生機會辨識")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                user_id = gr.Textbox(label="使用者 ID", placeholder="例如：工廠編號或員工帳號")
                user_role = gr.Radio([("工廠", "factory"), ("再利用機構", "reuse_org")], value="factory", label="使用者角色")
                waste = gr.Dropdown(label="廢棄物代碼", choices=[], filterable=True)
                industry = gr.Dropdown(label="行業別", choices=[], filterable=True)
                process = gr.Dropdown(label="製程別", choices=[], filterable=True)
                start_btn = gr.Button("開始", variant="primary")
                pdf_btn = gr.Button("下載總結報告（PDF）", visible=False)
                pdf_file = gr.File(label="總結報告（PDF）", visible=False)
                retry_btn = gr.Button("重新取得總結報告", visible=False, variant="stop")
            with gr.Column(scale=3):
                progress = gr.Markdown("尚未開始")
                chat = gr.Chatbot(height=600, group_consecutive_messages=False, label="對話")
                box = gr.Textbox(placeholder="請先在左側選好廢棄物與製程，按「開始」", show_label=False, submit_btn=True)
        outputs = [chat, progress, box, pdf_btn, retry_btn]

        async def load_codes(request: gr.Request):
            ctl = ctl_for(request)
            updates = []
            for kind in ("waste", "industry", "process"):
                try:
                    updates.append(gr.update(choices=await ctl.codes(kind), value=None))
                except BackendError as e:
                    gr.Warning(f"無法讀取代碼清單： {e}")
                    updates.append(gr.update(choices=[]))
            return updates

        def on_role(role):
            industry_label, process_label = code_labels(role)
            return gr.update(label=industry_label), gr.update(label=process_label)

        def on_start(uid, role, w, i, p, request: gr.Request):
            ctl = ctl_for(request)
            notify(ctl.start(uid, role, w, i, p))
            return view(ctl)

        async def on_send(text, request: gr.Request):
            ctl = ctl_for(request)
            if not (text or "").strip():
                yield view(ctl)
                return
            first = True
            # 只在第一次更新時清空輸入框：之後的進度更新不能蓋掉使用者正在打的字
            async for _ in ctl.send(text.strip()):
                yield view(ctl, clear=first)
                first = False

        async def on_retry(request: gr.Request):
            ctl = ctl_for(request)
            await ctl.show_report()
            return view(ctl)

        async def on_pdf(request: gr.Request):
            ctl = ctl_for(request)
            try:
                path = await ctl.download_pdf(Path(tempfile.mkdtemp()))
            except BackendError as e:
                # 下載失敗時說明原因（例如後端找不到中文字型回 503）
                gr.Warning(f"無法下載 PDF： {e}", duration=8)
                return gr.update(visible=False)
            return gr.update(value=str(path), visible=True)

        demo.load(load_codes, outputs=[waste, industry, process])
        user_role.change(on_role, user_role, [industry, process])
        start_btn.click(on_start, [user_id, user_role, waste, industry, process], outputs)
        # 處理中又送出時要立刻回「請稍候」：trigger_mode="multiple" 讓前端不丟掉第二次送出，
        # concurrency_limit=None 讓它不必排隊等前一個請求跑完；處理中的轉圈只蓋在對話框上
        box.submit(on_send, box, outputs, concurrency_limit=None, trigger_mode="multiple", show_progress_on=[chat])
        retry_btn.click(on_retry, None, outputs)
        pdf_btn.click(on_pdf, None, pdf_file)
    return demo


if __name__ == "__main__":
    build_app().launch()
