"""製程別代碼主檔：讀取 data/代碼.xlsx 的「製程代碼」工作表（新代碼、製程名稱）。

製程別一律以代碼表示（分析單位：廢棄物代碼 × 製程別代碼），統一補成 6 位數字串
（Excel 會把開頭的 0 吃掉，例如 80999 → "080999"）。
GET /api/reference/process_codes 提供給前端補缺項的製程別選單；模組 1 補缺項用 normalize()
檢查使用者送來的代碼是否存在。
"""
import logging
import re
from pathlib import Path

import openpyxl

_EXCEL_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "代碼.xlsx"
_SHEET = "製程代碼"
CODE_LENGTH = 6


def format_code(value) -> str:
    """數字代碼補成 6 位數字串，例如 80999 → "080999"。"""
    return str(int(value)).zfill(CODE_LENGTH)


def _load() -> list[dict]:
    if not _EXCEL_PATH.exists():
        logging.error("process-code master file not found: %s", _EXCEL_PATH)
        return []
    wb = openpyxl.load_workbook(_EXCEL_PATH, read_only=True, data_only=True)
    rows = wb[_SHEET].iter_rows(values_only=True)
    next(rows, None)  # 跳過欄位標題（新代碼、製程名稱）

    seen: dict[str, dict] = {}
    for row in rows:
        raw, name = row[0], row[1] if len(row) > 1 else None
        if raw is None or not str(raw).strip().isdigit():
            continue
        code = format_code(raw)
        if code not in seen:
            seen[code] = {"code": code, "name": name or ""}
    return list(seen.values())


PROCESS_CODES: list[dict] = _load()
_BY_CODE: dict[str, dict] = {p["code"]: p for p in PROCESS_CODES}


def name_for(code: str) -> str | None:
    """代碼 → 製程名稱；不在主檔中回傳 None。"""
    entry = _BY_CODE.get(code)
    return entry["name"] if entry else None


# 整個回答就是代碼（可在後面用括號附上名稱，例如「150005（紙容器製造程序）」）；
# 「不知道，大概第 2 條產線」這類句子不會被當成代碼
_CODE_ANSWER = re.compile(r"\s*(\d{1,6})\s*(?:[（(][^）)]*[）)])?\s*")


def normalize(text: str | None) -> str | None:
    """使用者的回答 → 6 位數製程代碼；不是代碼、或不在代碼表上回傳 None。"""
    match = _CODE_ANSWER.fullmatch(text or "")
    if not match:
        return None
    code = format_code(match.group(1))
    return code if code in _BY_CODE else None
