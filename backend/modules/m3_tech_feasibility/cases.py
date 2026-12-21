"""再利用案例：同一廢棄物代碼已有哪些機構以公告或許可再利用收受、做成什麼用途。

③ 提案時當方向參考（已被核准的用途比較可行）；不是 ③ 的來源，理由仍要靠搜尋到的網頁（⑥ 檢查網頁全文）。
"""
import logging
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import openpyxl

from modules.m3_tech_feasibility.config import settings


def _rows(wb, sheet: str, names: tuple[str, ...]):
    """依表頭欄名取欄（欄位會被搬動，照位置讀會悄悄讀錯）。"""
    rows = wb[sheet].iter_rows(values_only=True)
    header = [str(h).strip() if h is not None else "" for h in next(rows, ())]
    idx = [header.index(n) for n in names]
    for row in rows:
        yield [row[i] if i < len(row) else None for i in idx]


@lru_cache(maxsize=4)
def _load(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        logging.warning("reuse-case file not found: %s", path)
        return {}
    try:
        return _read(path)
    except Exception:
        # 工作表或欄位改名時不讓整個 ③ 失敗；沒有案例照常提案
        logging.exception("reuse-case file unreadable: %s", path)
        return {}


def _read(path: Path) -> dict[str, list[str]]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        announced: dict[str, list[str]] = defaultdict(list)
        for org, code in _rows(wb, "公告再利用", ("機構名稱", "再利用廢棄物代碼")):
            if code and org and org not in announced[code]:
                announced[code].append(org)
        permits: dict[str, list[str]] = defaultdict(list)
        for code, origin, use, unit in _rows(wb, "許可再利用", ("廢棄物", "廢棄物來源", "再利用用途", "許可單位")):
            line = f"許可再利用：來源「{origin}」→ 用途「{use}」（{unit}）"
            if code and line not in permits[code]:
                permits[code].append(line)
    finally:
        wb.close()
    out: dict[str, list[str]] = {}
    for code in announced.keys() | permits.keys():
        orgs = announced.get(code, [])
        head = [f"公告再利用：{len(orgs)} 家機構收受（例：{'、'.join(orgs[:3])}）"] if orgs else []
        out[code] = head + permits.get(code, [])[: settings.M3_MAX_CASES]
    return out


def cases_for(code: str, path: Path | None = None) -> list[str]:
    return _load(Path(path or settings.M3_CASES_PATH)).get(code, [])
