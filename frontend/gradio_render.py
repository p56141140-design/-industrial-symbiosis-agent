"""每站成果（後端 progress 事件的 result）轉成對話框的 markdown：由 frontend/app.R 逐行移植。

兩個前端（R Shiny、Gradio）顯示的文字必須一字不差，所以規則只照搬、不改寫；
改任何一邊時另一邊要一起改，eval/tests/test_gradio_frontend.py 會用同樣的輸入比對兩邊的輸出。
"""

SCENARIO_TEXT = {"1": "完整流程（不知道怎麼處理）", "2": "找再利用技術", "3": "確認技術的法規風險"}


def or_default(x, default: str = ""):
    """R 版的 or_default：NULL、空清單時用預設值（空字串不算空）。"""
    if x is None or (isinstance(x, (list, dict)) and len(x) == 0):
        return default
    return x


def _s(x) -> str:
    # R 的 paste0 遇到 NULL 時那一段直接省略
    return "" if x is None else str(x)


def md_cell(x) -> str:
    return str(or_default(x, "—")).replace("\n", " ").replace("|", "／")


def status_text(x: dict) -> str:
    if x.get("grounding") is None:
        return "未檢查"
    reason = x.get("grounding_reason")
    return _s(x["grounding"]) + (f"（{reason}）" if reason is not None else "")


def m3_markdown(tf: dict) -> str:
    out = ["**技術篩選結果**"]
    for r in or_default(tf.get("results"), []):
        out += ["", "廢棄物 " + _s(r.get("waste_code")), "", "| 技術 | 產品用途 | 理由 | ⑥ 來源判斷 |", "|---|---|---|---|"]
        candidates = r.get("candidates") or []
        for c in candidates:
            out.append(f"| {md_cell(c.get('tech_name'))} | {md_cell(c.get('application'))} | "
                       f"{md_cell(c.get('reason'))} | {md_cell(status_text(c))} |")
        if len(candidates) == 0:
            out.append("| （沒有找到可行的技術） | | | |")
    return "\n".join(out)


# ④ 每項依輔導人員回覆業者的順序：結論 → 原因 → 補充說明；不列引用條文與需要確認的問題（理由見 app.R）
def bullets(x) -> list[str]:
    return ["- " + _s(v).replace("\n", " ") for v in (x or [])]


def m4_markdown(reg: dict) -> str:
    out = ["**法規風險確認結果**"]
    for f in or_default(reg.get("findings"), []):
        out += ["", "#### " + _s(f.get("tech_name")) + "（" + _s(f.get("product_use")) + "）", "",
                "**結論：" + _s(f.get("verdict")) + "**", "", "**原因**", *bullets(f.get("reasons"))]
        out += ["", "**補充說明**",
                "- 主管機關：" + _s(or_default(f.get("authority"), "未查到")),
                "- 適用的再利用項目：" + _s(or_default(f.get("applicable_item"), "未查到")),
                "- 申請流程：" + _s(or_default(f.get("procedure"), "未查到")),
                "- 施行日：" + _s(or_default(f.get("effective"), "未查到")),
                "- ⑥ 來源判斷：" + status_text(f)]
    return "\n".join(out)


def m6_markdown(g: dict) -> str:
    out = ["**⑥ 來源確認：" + _s(or_default(g.get("outcome"), "未執行")) + "**　" + _s(or_default(g.get("summary")))]
    if g.get("issues"):
        out += ["", *("- " + _s(i) for i in g["issues"])]
    return "\n".join(out)


STATION_MARKDOWN = {"m3": m3_markdown, "m4": m4_markdown, "m6": m6_markdown}
