"""行業別代碼主檔：讀取 data/代碼.xlsx 的「行業別代碼」工作表（細類、行業名稱）。

前端開單時選行業別（GET /api/reference/industry_codes）；API 用 name_for() 檢查代碼存在，
① 結束時把行業名稱寫進必要資訊，交給 ③ ④ 參考。
"""
import logging
from pathlib import Path

import openpyxl

_EXCEL_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "代碼.xlsx"


def _load() -> list[dict]:
    if not _EXCEL_PATH.exists():
        logging.error("industry-code master file not found: %s", _EXCEL_PATH)
        return []
    wb = openpyxl.load_workbook(_EXCEL_PATH, read_only=True, data_only=True)
    rows = wb["行業別代碼"].iter_rows(min_row=2, values_only=True)  # 跳過欄位標題
    seen: dict[str, dict] = {}
    for code, name, *_ in rows:
        if code is not None and str(code).strip() not in seen:
            seen[str(code).strip()] = {"code": str(code).strip(), "name": name or ""}
    return list(seen.values())


INDUSTRY_CODES: list[dict] = _load()
_BY_CODE: dict[str, str] = {i["code"]: i["name"] for i in INDUSTRY_CODES}


def name_for(code: str) -> str | None:
    """代碼 → 行業名稱；不在主檔中回傳 None。"""
    return _BY_CODE.get(code)
