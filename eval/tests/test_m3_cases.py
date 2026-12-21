"""③ 參考再利用案例：依代碼從案例 Excel 篩出案例，放進廢棄物資料。用 tempfile 建假 Excel，不讀真的檔案。"""
import tempfile
import unittest
from pathlib import Path

import openpyxl

from modules.m3_tech_feasibility.cases import cases_for
from modules.m3_tech_feasibility.prompts import NO_DATA, waste_block
from modules.m3_tech_feasibility.schemas import WasteInput


def _excel(path: Path) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "公告再利用"
    ws.append(["縣市別", "機構名稱", "再利用廢棄物代碼", "廢棄物名稱"])
    for i in range(4):
        ws.append(["臺北市", f"甲{i}公司", "R-0701", "廢木材"])
    ws2 = wb.create_sheet("許可再利用")
    ws2.append(["縣市別", "機構名稱", "總許可量", "尚餘許可量", "單位", "廢棄物", "廢棄物名稱", "廢棄物來源",
                "再利用用途", "許可單位"])
    ws2.append(["新北市", "乙公司", 1, 1, "公噸", "D-0902", "氟化鈣污泥", "二極體製造", "水泥原料", "經濟部"])
    ws2.append(["新北市", "丙公司", 1, 1, "公噸", "D-0902", "氟化鈣污泥", "二極體製造", "水泥原料", "經濟部"])
    for i in range(6):
        ws2.append(["臺中市", f"丁{i}", 1, 1, "公噸", "D-1199", "飛灰", f"來源{i}", "磚", "經濟部"])
    p = path / "cases.xlsx"
    wb.save(p)
    return p


class CasesTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = _excel(Path(self.dir.name))

    def tearDown(self):
        self.dir.cleanup()

    def test_announced_cases_merged(self):
        lines = cases_for("R-0701", self.path)
        self.assertEqual(lines, ["公告再利用：4 家機構收受（例：甲0公司、甲1公司、甲2公司）"])

    def test_permit_cases_dedup_and_limit(self):
        self.assertEqual(cases_for("D-0902", self.path), ["許可再利用：來源「二極體製造」→ 用途「水泥原料」（經濟部）"])
        self.assertEqual(len(cases_for("D-1199", self.path)), 5)

    def test_renamed_sheet_returns_empty(self):
        wb = openpyxl.load_workbook(self.path)
        wb["許可再利用"].title = "改名"
        bad = Path(self.dir.name) / "bad.xlsx"
        wb.save(bad)
        with self.assertLogs(level="ERROR"):
            self.assertEqual(cases_for("D-0902", bad), [])

    def test_missing_file_returns_empty(self):
        self.assertEqual(cases_for("D-0902", Path(self.dir.name) / "none.xlsx"), [])


class WasteBlockTests(unittest.TestCase):
    def test_waste_block_lists_cases(self):
        text = waste_block(WasteInput(waste_code="D-0902", cases=["許可再利用：來源「甲」→ 用途「乙」（經濟部）"]))
        self.assertIn("已核准的再利用案例", text)
        self.assertIn("  - 許可再利用：來源「甲」→ 用途「乙」（經濟部）", text)

    def test_waste_block_without_cases(self):
        text = waste_block(WasteInput(waste_code="D-0902"))
        self.assertIn(f"理由仍需搜尋到的來源）：{NO_DATA}", text)


if __name__ == "__main__":
    unittest.main()
