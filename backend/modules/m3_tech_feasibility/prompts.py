"""模組 3 的提示詞：系統提示詞由 SOP 組成（共用守則 core/sop_common.md ＋ 本模組 sop/ 中該 agent 的手冊），
每個代碼的廢棄物資料由 waste_block() 組成。

SOP 文件就是提示詞的唯一來源：改 agent 的行為請改 sop/ 的手冊，不在程式裡另外寫一份。
"""
from pathlib import Path
from typing import TYPE_CHECKING

from modules.m3_tech_feasibility.config import settings
from modules.m3_tech_feasibility.schemas import Critique, FactSheet, ProposedTech, WasteInput

if TYPE_CHECKING:                     # returns.py 經由 ⑥ 間接匯入本檔，執行時匯入會循環
    from modules.m3_tech_feasibility.returns import ReturnRequest

_CORE_SOP = Path(__file__).resolve().parents[2] / "core" / "sop_common.md"
_SOP_DIR = Path(__file__).resolve().parent / "sop"

NO_DATA = "（無資料）"


def read_sop(path: Path) -> str:
    """讀一份手冊（③、⑥ 共用）；去掉前後空白，接在共用守則後面時分隔線才不會多出空行。"""
    return path.read_text(encoding="utf-8").strip()


def with_common_sop(manual_text: str) -> str:
    """共用守則＋一份手冊的內容（③、⑥ 共用）。"""
    return f"{read_sop(_CORE_SOP)}\n\n---\n\n{manual_text}"


def system_prompt(manual: str, role: str | None = None, searches: int | None = None) -> str:
    """共用守則＋該 agent 的手冊（例如 "tech_agent.md"）；手冊中的 {max_candidates} 換成每代碼上限，
    {max_searches} 換成這個角色的搜尋次數（searches 有值時用它，例如 ⑥ 退回時的額度；否則用 M3_SEARCH_QUOTAS）。"""
    own = read_sop(_SOP_DIR / manual).replace("{max_candidates}", str(settings.M3_MAX_CANDIDATES))
    if searches is None and role is not None:
        searches = settings.M3_SEARCH_QUOTAS.get(role, 0)
    if searches is not None:
        own = own.replace("{max_searches}", str(searches))
    return with_common_sop(own)


def waste_block(w: WasteInput) -> str:
    """一個代碼的廢棄物資料（辯論各角色共用）。"""
    def v(value: str | None) -> str:
        return value or NO_DATA

    process = w.process_code or NO_DATA
    if w.process_name:
        process = f"{process} {w.process_name}"
    return "\n".join([
        "[廢棄物]",
        f"- 廢棄物代碼：{w.waste_code}" + (f"（{w.waste_name}）" if w.waste_name else ""),
        f"- 廢棄物詳細說明：{v(w.description)}",
        f"- 來源製程別：{process}",
        f"- 成分與狀態：{v(w.composition)}",
        f"- 已知物化性質：{v(w.properties)}",
        f"- 產生量：{v(w.quantity_text)}",
        f"- 現況流向：{v(w.current_handling)}",
        "- 已核准的再利用案例（僅供參考方向，理由仍需搜尋到的來源）："
        + ("".join(f"\n  - {c}" for c in w.cases) if w.cases else NO_DATA),
    ])


def build_return_block(req: "ReturnRequest") -> str:
    """⑥ 退回 ③ 時接在原本任務後面的段落（A、C、E 共用）：被退回的項目與 ⑥ 的判斷、鎖定的其他項目、新的任務。
    禁用用途＝這兩段列出的所有用途；程式另外會擋掉字面相同的用途。"""
    failed = [f"- 技術：{t.tech_name}｜用途：{t.application}｜⑥ 的判斷：{note or '（無）'}"
              for t, note in zip(req.failed, req.notes)]
    kept = [f"- 技術：{t.tech_name}｜用途：{t.application}" for t in req.kept] or ["- （沒有）"]
    return "\n\n".join([
        "[退回：模組 ⑥ 查不到來源支持的項目]\n" + "\n".join(failed),
        "[已保留的項目（不能再提）]\n" + "\n".join(kept),
        f"[任務]\n另外提出最多 {req.slots} 項新的技術；用途不能和上面任何一項相同。",
    ])


# ---------------------------------------------------------------------------
# 辯論各輪的提示詞（4C 的 Communication：只給必要的資訊，不給完整對話紀錄）
# - 各自提案：廢棄物資料＋事實，看不到別人的提案
# - 每一輪質疑：廢棄物資料＋事實＋目前的提案清單＋「上一輪」的質疑（更早的不給）
# - manager：事實＋最後的提案清單＋最後一輪的質疑
# - ⑥ 退回後的辯論：每一輪都另加退回段落（build_return_block），事實沿用第一次的
# ---------------------------------------------------------------------------

ROLE_LABELS = {"waste": "waste_agent", "tech": "tech_agent", "consultant": "consultant", "manager": "manager"}
ROLE_PREFIX = {"tech": "T", "consultant": "C"}


def _facts_block(sheet: FactSheet) -> str:
    lines = ["[廢棄物事實]（waste_agent 整理）"]
    for f in sheet.facts:
        line = f"- {f.item}：{f.content}" + ("（推想）" if f.inferred else "")
        if f.source_urls:
            line += f"（來源：{'、'.join(f.source_urls)}）"
        lines.append(line)
    if sheet.missing:
        lines.append(f"- 無法取得：{'、'.join(sheet.missing)}")
    return "\n".join(lines)


def _evidence_text(p: ProposedTech) -> str:
    """一句一證的證據：每句「說法（網址：「引句」）」；沿用時照抄。"""
    return "；".join(f"{e.claim}（{e.url}：「{e.quote}」）" for e in p.evidence) or "無"


def _tech_text(p: ProposedTech) -> str:
    """一項技術的完整內容（辯論的提案清單用）。"""
    return (f"技術：{p.tech_name}｜用途：{p.application}｜取代：{p.replaced_material}｜"
            f"理由：{p.reason}｜證據：{_evidence_text(p)}")


def _board_block(board: dict[str, ProposedTech]) -> str:
    lines = ["[目前的提案清單]"]
    lines += [f"- {pid}｜{_tech_text(p)}" for pid, p in board.items()]
    return "\n".join(lines) if board else "[目前的提案清單]\n- （沒有提案）"


def _critiques_block(critiques: list[tuple[str, Critique]], round_no: int) -> str:
    lines = [f"[第 {round_no} 輪的質疑]"]
    lines += [f"- {ROLE_LABELS[role]} 對 {c.target}：{c.comment}" for role, c in critiques] or ["- （沒有質疑）"]
    return "\n".join(lines)


def build_facts_prompt(w: WasteInput) -> str:
    return f"{waste_block(w)}\n\n[任務]\n依操作手冊整理這項廢棄物的事實；缺的資料可以上網查。"


def _extra(extra: str | None) -> list[str]:
    """⑥ 退回時的段落（build_return_block）：接在各輪原本的任務之前，其餘資訊與流程不變。"""
    return [extra] if extra else []


def build_propose_prompt(w: WasteInput, sheet: FactSheet, extra: str | None = None) -> str:
    return "\n\n".join([waste_block(w), _facts_block(sheet), *_extra(extra),
                        f"[任務]\n依操作手冊提出你的再利用技術與用途（最多 {settings.M3_MAX_CANDIDATES} 項）。"])


def build_critique_prompt(role: str, w: WasteInput, sheet: FactSheet, board: dict[str, ProposedTech],
                          last_critiques: list[tuple[str, Critique]], round_no: int, extra: str | None = None) -> str:
    """第 round_no 輪質疑的輸入；last_critiques 是上一輪（round_no - 1）的質疑，第 1 輪為空。"""
    blocks = [waste_block(w), _facts_block(sheet), _board_block(board)]
    if round_no > 1:
        blocks.append(_critiques_block(last_critiques, round_no - 1))
    if role in ROLE_PREFIX:
        own = [pid for pid in board if pid.startswith(ROLE_PREFIX[role])]
        task = (f"[任務]\n第 {round_no} 輪質疑：你的提案：{'、'.join(own) or '無'}。"
                f"質疑別人的提案，並回覆對你的質疑；最後列出修正或補充後你自己的完整提案清單"
                f"（最多 {settings.M3_MAX_CANDIDATES} 項）。修正或保留的提案在 based_on 填原本的編號，"
                f"原本的證據會自動保留；新增的提案 based_on 留空。刪除的提案列在 removed 並寫理由。")
    else:
        task = f"[任務]\n第 {round_no} 輪質疑：只核對事實——檢查每項提案是否和廢棄物事實矛盾，不提出新技術。"
    return "\n\n".join([*blocks, *_extra(extra), task])


def build_manager_prompt(w: WasteInput, sheet: FactSheet, board: dict[str, ProposedTech],
                         last_critiques: list[tuple[str, Critique]], last_round: int, extra: str | None = None,
                         limit: int | None = None) -> str:
    """limit 是最多挑幾項：⑥ 退回時是被退回的項數（和退回段落一致，不同時出現每代碼上限），否則是每代碼上限。"""
    limit = settings.M3_MAX_CANDIDATES if limit is None else limit
    return "\n\n".join([
        waste_block(w), _facts_block(sheet), _board_block(board), _critiques_block(last_critiques, last_round),
        *_extra(extra),
        f"[任務]\n只能從上面的提案清單中挑選，最多 {limit} 項，填提案編號；不可以自己提出新技術。",
    ])
