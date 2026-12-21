"""廢棄物代碼主檔：讀取 data/代碼.xlsx 的「廢棄物代碼」工作表（依表頭找類別、代碼、名稱欄）。

後端的單一來源：GET /api/reference/waste_codes 提供給前端勾選畫面的加選選單，
模組 1 用它顯示代碼名稱、檢查使用者加選的代碼是否存在。
"""
import logging
from pathlib import Path

import openpyxl

_EXCEL_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "代碼.xlsx"
_SHEET = "廢棄物代碼"

# 依表頭欄名找欄位（新舊兩版的表頭都認得）：欄位會被人搬動或插欄，照位置讀會悄悄讀錯
_COLUMNS = {"code": ("代碼", "廢棄物代碼"), "name": ("名稱", "廢棄物名稱或成分"), "category": ("類別", "分類")}


def _load(path: Path = _EXCEL_PATH) -> list[dict]:
    if not path.exists():
        logging.error("waste-code master file not found: %s", path)
        return []
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)  # 只讀試算表計算後的值，忽略 Excel 公式
    try:
        rows = wb[_SHEET].iter_rows(values_only=True)
        header = [None if h is None else str(h).strip() for h in next(rows, ())]
        col = {k: next((header.index(c) for c in cands if c in header), None) for k, cands in _COLUMNS.items()}
        if col["code"] is None or col["name"] is None:
            # 讀錯欄位會讓整個代碼清單錯掉；寧可在啟動時就失敗
            raise ValueError(f"代碼表「{_SHEET}」工作表找不到「代碼」或「名稱」欄（表頭：{header}）")
        seen: dict[str, dict] = {}
        for row in rows:
            row = list(row) + [None] * len(header)
            code, name = row[col["code"]], row[col["name"]]
            category = row[col["category"]] if col["category"] is not None else None
            if not code or code in seen:
                continue
            seen[code] = {"code": code, "name": name or "", "category": category or ""}
        return list(seen.values())
    finally:
        wb.close()


WASTE_CODES: list[dict] = _load() #執行 _load()將資料快取至全域變數，避免每次查詢都重新讀取檔案
_BY_CODE: dict[str, dict] = {w["code"]: w for w in WASTE_CODES}

#給代碼，回傳中文名稱（不在主檔中回傳 None）
def name_for(code: str) -> str | None:
    entry = _BY_CODE.get(code)
    return entry["name"] if entry else None
