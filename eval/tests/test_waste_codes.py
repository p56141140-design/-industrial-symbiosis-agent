"""廢棄物代碼主檔（backend/core/waste_codes.py）依表頭欄名讀取的測試。

Run from requirement_analyst_system/eval/:
    python -m unittest tests.test_waste_codes -v
"""
import tempfile
import unittest
from pathlib import Path

import openpyxl

from core import waste_codes


def _xlsx(path: Path, header, rows) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "廢棄物代碼"
    ws.append(header)
    for r in rows:
        ws.append(list(r))
    wb.save(path)
    return path


class WasteCodesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_new_layout(self):
        path = _xlsx(self.tmp / "c.xlsx", [None, "類別", "類別名稱", "代碼", "名稱", "代碼2", "說明"],
                     [(None, "D 類", "一般事業廢棄物", "D-0902", "無機性污泥", "D-0902", "說明")])
        self.assertEqual(waste_codes._load(path), [{"code": "D-0902", "name": "無機性污泥", "category": "D 類"}])

    def test_old_layout(self):
        path = _xlsx(self.tmp / "c.xlsx", ["分類", "廢棄物代碼", "廢棄物名稱或成分", "備註"],
                     [(None, "D-0902", "無機性污泥", None)])
        self.assertEqual(waste_codes._load(path), [{"code": "D-0902", "name": "無機性污泥", "category": ""}])

    def test_missing_columns_raise(self):
        path = _xlsx(self.tmp / "c.xlsx", ["編號", "中文"], [("D-0902", "無機性污泥")])
        with self.assertRaises(ValueError):
            waste_codes._load(path)

    def test_real_file_has_names(self):
        # 真實代碼表讀得到名稱（欄位讀錯時名稱會是空白或類別名稱）
        self.assertEqual(waste_codes.name_for("D-0902"), "無機性污泥")


if __name__ == "__main__":
    unittest.main()
