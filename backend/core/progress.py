"""各站送給前端的進度訊息：「目前進行……」與階段（只到階段，不含每次搜尋或讀了哪一條）。

比喻：外送 App 的「店家備餐中 → 外送員取餐」。各站用 LangGraph 的 custom stream 送出
{"station", "kind", "text"}（kind：start＝這一站開始、step＝一個階段），api.py 轉成 SSE 的 status 事件。

用法：站的本體包在 `with progress.bind("m3"):` 裡，裡面任何地方（含 asyncio.gather 的子任務）呼叫 report()。
用 ContextVar 存 writer，而不是在內層自己取：③ 的辯論是另一個 graph 的 ainvoke，在那裡取到的 writer
不會傳到外層的串流。不在 graph 裡（單元測試直接呼叫 node）時什麼都不送，也不報錯。
"""
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

RUNNING_LABELS = {"m1": "需求訪談", "m3": "技術篩選", "m4": "法規風險確認", "m6": "來源確認"}
# 費時的站（多個 agent、上網搜尋、讀全文）一站要數分鐘，畫面又沒有其他變化，先講明要等，免得使用者以為當掉；
# ① 是對話本身、很快，不加
WAIT_HINTS = {"m3": "（約需數分鐘，請稍候）", "m4": "（約需數分鐘，請稍候）", "m6": "（約需數分鐘，請稍候）"}

_current: ContextVar[tuple[str, Callable[[dict], None]] | None] = ContextVar("progress_writer", default=None)


def _writer() -> Callable[[dict], None] | None:
    try:
        from langgraph.config import get_stream_writer
        return get_stream_writer()
    except RuntimeError:
        return None          # 不在 graph 裡


@contextmanager
def bind(station: str) -> Iterator[None]:
    """這一站開始：送出「目前進行<站名>」，之後的 report() 都算這一站。"""
    writer = _writer()
    token = _current.set((station, writer) if writer else None)
    try:
        _send({"station": station, "kind": "start", "text": f"目前進行{RUNNING_LABELS.get(station, station)}{WAIT_HINTS.get(station, '')}"})
        yield
    finally:
        _current.reset(token)


def report(text: str) -> None:
    """送出一個階段（繁體中文）；沒有 bind 或不在 graph 裡時不做事。"""
    bound = _current.get()
    if bound:
        _send({"station": bound[0], "kind": "step", "text": text})


def _send(event: dict) -> None:
    bound = _current.get()
    if not bound:
        return
    try:
        bound[1](event)
    except Exception:
        # 進度只是顯示用，送不出去不能讓流程失敗
        logging.warning("failed to send progress event", exc_info=True)
