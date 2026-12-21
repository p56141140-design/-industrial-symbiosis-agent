"""總結報告（⑥ 之後）：把訪談整理、④ 向業者釐清的問與答、可行的再利用技術、法規風險整理成條列，
給前端顯示（markdown）與下載（PDF）。

- 報告由程式組合，不經過 LLM：內容都是各站已經產出、經 ⑥ 檢查過的成果
- 只列 ⑥ 通過的項目（通過、修正後通過、退回後通過）；有省略時寫明省略幾項，避免讀者以為只有這些
- 法規風險只列結論、原因、補充說明：待確認的問題已在「法規釐清問答」，⑥ 的判斷不給業者看
"""
from dataclasses import dataclass, field
from datetime import date, datetime

from core import industry_codes, process_codes
from core.config import settings
from modules.m1_requirement import interview
from modules.m1_requirement.field_schema import SUB_ITEMS

GROUNDED = {"通過", "修正後通過", "退回後通過"}
SCENARIO_TEXT = {1: "完整流程（不知道怎麼處理）", 2: "找再利用技術", 3: "確認技術的法規風險"}
ROLE_TEXT = {"factory": "工廠", "reuse_org": "再利用機構"}


@dataclass
class Item:
    text: str
    children: list[str] = field(default_factory=list)


@dataclass
class Section:
    title: str
    items: list[Item] = field(default_factory=list)


def _basic(values: dict, finished: str | None) -> Section:
    role = values.get("user_role", "factory")
    source = "廢棄物產源的" if role == "reuse_org" else ""
    codes = "、".join(interview.waste_label(c) for c in values.get("selected_codes", []))
    return Section("基本資料", [
        # 流程完成那天（工單最後一次存檔的時間，換成本機時區）；沒有時才用今天
        Item(f"完成日期：{datetime.fromisoformat(finished).astimezone().date().isoformat() if finished else date.today().isoformat()}"),
        Item(f"使用者角色：{ROLE_TEXT.get(role, role)}"),
        Item(f"情境：{SCENARIO_TEXT.get(values.get('scenario'), '—')}"),
        Item(f"廢棄物：{codes}"),
        Item(f"{source}行業別：{industry_codes.name_for(values['industry_code']) or values['industry_code']}"),
        Item(f"{source}製程別：{process_codes.name_for(values['process_code']) or values['process_code']}"),
    ])


def _interview(values: dict) -> Section:
    m1 = values.get("m1")
    if not m1:
        return Section("一、訪談整理", [Item("（沒有訪談紀錄）")])

    def line(sub_id: str, code: str | None) -> str:
        return f"{SUB_ITEMS[sub_id]['label']}：{interview.value(m1, sub_id, code) or '待輔導人員確認'}"
    items = [Item(line(i, None)) for i, c in interview.slots(m1) if c is None]
    for code in m1["codes"]:
        items.append(Item(interview.waste_label(code), [line(i, c) for i, c in interview.slots(m1) if c == code]))
    return Section("一、訪談整理", items)


def _clarify(values: dict) -> Section:
    clarify = values.get("m4_clarify") or {}
    history = clarify.get("history") or []
    if not history and clarify.get("answers"):
        # 改成多輪之前存的工單只有一輪的 questions／answers
        history = [{"round": 1, "questions": clarify["questions"], "answers": clarify["answers"]}]
    if not history:
        return Section("二、法規釐清問答", [Item("這次沒有需要向業者釐清的問題")])
    items = []
    for h in history:
        prefix = f"第 {h['round']} 輪：" if len(history) > 1 else ""
        items += [Item(f"{prefix}{q}", [f"回應：{a or '（未回答）'}"]) for q, a in zip(h["questions"], h["answers"])]
    return Section("二、法規釐清問答", items)


def _techs(values: dict) -> Section:
    if values.get("scenario") == 3:
        items = [Item(f"{p.planned_tech}（{p.product_use}）", [f"廢棄物：{interview.waste_label(code)}", "使用者評估中的再利用方式"])
                 for code, p in (values.get("reuse_plans") or {}).items()]
        # 情境 3 列的是使用者自己的技術，沒經過 ③ 與 ⑥，不能稱為「可行」
        return Section("三、評估中的再利用技術", items or [Item("（沒有資料）")])
    tf = values.get("tech_feasibility")
    items, skipped = [], 0
    for r in (tf.results if tf else []):
        for c in r.candidates:
            if c.grounding not in GROUNDED:
                skipped += 1
                continue
            children = [f"廢棄物：{interview.waste_label(r.waste_code)}", f"用途：{c.application}"]
            if c.replaced_material and c.replaced_material != "不確定":
                children.append(f"取代原料：{c.replaced_material}")
            items.append(Item(c.tech_name, children))             # 用途寫在下一行，標題不重複
    if not items:
        items.append(Item("沒有經來源確認通過的技術"))
    if skipped:
        items.append(Item(f"已省略 {skipped} 項未通過來源確認的技術"))
    return Section("三、可行的再利用技術", items)


def _regulation(values: dict) -> Section:
    reg = values.get("regulation")
    items, skipped = [], 0
    for f in (reg.findings if reg else []):
        if f.grounding not in GROUNDED:
            skipped += 1
            continue
        children = [f"結論：{f.verdict}", *(f"原因：{r}" for r in f.reasons),
                    f"主管機關：{f.authority}", f"適用的再利用項目：{f.applicable_item}",
                    f"申請流程：{f.procedure}", f"施行日：{f.effective}"]
        items.append(Item(f"{f.tech_name}（{f.product_use}）", children))
    if not items:
        items.append(Item("沒有經來源確認通過的法規判斷"))
    if skipped:
        items.append(Item(f"已省略 {skipped} 項未通過來源確認的法規判斷"))
    return Section("四、法規風險", items)


def build_report(values: dict, finished: str | None = None) -> list[Section]:
    """依工單（流程完成後）組出報告各段；finished＝流程完成的時間（ISO 格式）。"""
    return [_basic(values, finished), _interview(values), _clarify(values), _techs(values), _regulation(values)]


def to_markdown(sections: list[Section]) -> str:
    out = ["# 再利用評估總結報告"]
    for s in sections:
        out += ["", f"## {s.title}"]
        for it in s.items:
            out.append(f"- {it.text}")
            out += [f"  - {c}" for c in it.children]
    return "\n".join(out)


def to_pdf(sections: list[Section]) -> bytes:
    """產生 PDF。中文需要 CJK 字型，預設用 Windows 的微軟正黑體（REPORT_FONT_PATH、REPORT_FONT_INDEX 可改）。"""
    from fpdf import FPDF

    pdf = FPDF(format="A4")
    pdf.set_margins(18, 18, 18)
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_font("cjk", fname=settings.REPORT_FONT_PATH, collection_font_number=settings.REPORT_FONT_INDEX)
    pdf.add_page()
    pdf.set_font("cjk", size=18)
    pdf.multi_cell(0, 11, "再利用評估總結報告", new_x="LMARGIN", new_y="NEXT")
    for s in sections:
        pdf.ln(3)
        pdf.set_font("cjk", size=14)
        pdf.multi_cell(0, 9, s.title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("cjk", size=11)
        for it in s.items:
            _bullet(pdf, 0, "•", it.text)
            for c in it.children:
                _bullet(pdf, 6, "–", c)
    return bytes(pdf.output())


def _bullet(pdf, indent: float, mark: str, text: str) -> None:
    """符號與文字分開畫：文字很長換行時，續行對齊文字開頭，也不會在符號後面就斷行（中文沒有空格可斷）。"""
    pdf.set_x(pdf.l_margin + indent)
    pdf.cell(5, 7, mark)
    pdf.multi_cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
