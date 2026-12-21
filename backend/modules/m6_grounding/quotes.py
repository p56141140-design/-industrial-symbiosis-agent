"""引句比對（子專案 2；docs/建置紀錄/模組6建置.md G1）：agent 附的引句，是否逐字出現在它當時看到的搜尋摘要裡。

比喻：交作業時的自動檢查機——引用的那句話在不在參考資料裡，當場就驗；是否真的支持論點，由 ⑥ 之後判斷。
- 比對前先正規化（全形半形、空白、換行、大小寫），只差這些的視為相同
- 同一個網址在不同次搜尋的摘要可能不同，引句出現在任一份即可；失敗那次執行的搜尋不算（SearchLog.snippets_for）
- ③ 的 agent 交出結果時檢查（agents.run_role）：引句錯就在同一段對話請它改一次，仍錯就拿掉，不讓整題失敗；
  網址不是這一題搜尋到的直接拿掉
"""
import unicodedata
from collections.abc import Iterator

from pydantic import BaseModel

from modules.m6_grounding.config import settings
from tools.web_search import SearchLog


def normalize(text: str) -> str:
    """全形轉半形（NFKC）、去掉所有空白、轉小寫。"""
    return "".join(unicodedata.normalize("NFKC", text).split()).lower()


# 引句正規化後至少幾個字（值在 config.py 的 M6_MIN_QUOTE_CHARS，可由 .env 覆寫）
MIN_QUOTE_CHARS = settings.M6_MIN_QUOTE_CHARS


def bad_evidence(holder, log: SearchLog) -> list:
    """holder（有 evidence 欄位的 model）中錯的證據：網址不是這一題通過過濾的、引句太短，或引句不在該網址的任何一份摘要裡。"""
    kept = log.kept_urls()
    bad = []
    for e in holder.evidence:
        quote = normalize(e.quote)
        if e.url not in kept or len(quote) < MIN_QUOTE_CHARS \
                or not any(quote in normalize(s) for s in log.snippets_for(e.url)):
            bad.append(e)
    return bad


def strip_bad_evidence(holder, log: SearchLog) -> None:
    """就地拿掉錯的證據。"""
    bad = {id(e) for e in bad_evidence(holder, log)}
    holder.evidence = [e for e in holder.evidence if id(e) not in bad]


def iter_holders(out) -> Iterator[BaseModel]:
    """走訪輸出中所有有 evidence 欄位的 model（含巢狀的 model 與 list）。"""
    if isinstance(out, BaseModel):
        if "evidence" in type(out).model_fields:
            yield out
        for name in type(out).model_fields:
            yield from iter_holders(getattr(out, name))
    elif isinstance(out, list):
        for x in out:
            yield from iter_holders(x)


def quote_problems(out, log: SearchLog) -> list:
    """輸出中「網址有搜到、但引句不在該網址摘要裡」的證據（值得請 agent 改正的）。"""
    kept = log.kept_urls()
    return [e for h in iter_holders(out) for e in bad_evidence(h, log) if e.url in kept]


def fix_request(problems: list) -> str:
    """請 agent 改正引句的訊息（接在同一段對話後面）。"""
    lines = "\n".join(f"- 網址 {e.url}｜引句「{e.quote}」" for e in problems)
    return ("以下引句不在該網址的搜尋摘要裡。引句要逐字抄摘要原文；找不到依據的說法就刪掉。"
            f"請改正後重新交出完整的結果：\n{lines}")


def strip_unsupported(out, log: SearchLog) -> None:
    """拿掉輸出中所有錯的證據（網址不是這一題搜尋到的，或引句不在摘要裡）。"""
    for h in iter_holders(out):
        strip_bad_evidence(h, log)
