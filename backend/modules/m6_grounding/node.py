"""模組 ⑥ 資料來源確認（必經）：graph 的一站，也是最後一站。

每站做完就檢查來源（③ 交出前由 check.ground() 檢查並修正；④ 交出前由 regulation.check_regulation_sources()
檢查並退回 1 次），這一站只彙整各項的狀態，寫成 GroundingReport，並把工單標為已完成。
檢查範圍依情境：情境 1、2 彙整 ③ 技術來源＋④ 法規來源；情境 3 只有 ④ 法規來源（不經過 ③）。
"""
from collections import Counter

from core import progress
from core.contracts import GroundingItem, GroundingReport
from orchestrator.state import PipelineState

PASSED = ("通過", "修正後通過", "退回後通過")
UNCHECKED = "未檢查"
UNSUPPORTED = "沒有來源支持"
UNAVAILABLE = "全文無法取得"


def _items(state: PipelineState) -> list[GroundingItem]:
    items = []
    tf = state.get("tech_feasibility")
    if tf and state.get("scenario") != 3:
        items += [GroundingItem(module="m3", waste_code=r.waste_code, title=f"{c.tech_name}（{c.application}）",
                                status=c.grounding or UNCHECKED)
                  for r in tf.results for c in r.candidates]
    reg = state.get("regulation")
    if reg:
        items += [GroundingItem(module="m4", waste_code=f.waste_code, title=f"{f.tech_name}（{f.product_use}）",
                                status=f.grounding or UNCHECKED, reason=f.grounding_reason)
                  for f in reg.findings]
    return items


def node(state: PipelineState) -> dict:
    with progress.bind("m6"):
        progress.report("彙整各項來源檢查")
        items = _items(state)
    counts = Counter(i.status for i in items)
    issues = [f"{i.module}：{i.waste_code} 的「{i.title}」：{i.status}" + (f"－{i.reason}" if i.reason else "")
              for i in items if i.status not in PASSED]
    # 三種結果：有「沒有來源支持」＝不通過；否則有全文無法取得或未檢查＝需人工確認；否則通過。
    # 沒有任何項目（例如 ③ 整題失敗）不算通過
    if not items or any(i.status == UNSUPPORTED for i in items):
        outcome = "不通過"
    elif any(i.status in (UNCHECKED, UNAVAILABLE) for i in items):
        outcome = "需人工確認"
    else:
        outcome = "通過"
    summary = (f"共檢查 {len(items)} 項：" + "、".join(f"{k} {v} 項" for k, v in counts.items())
               if items else "沒有任何項目，無法確認來源")
    return {"grounding": GroundingReport(outcome=outcome, summary=summary, issues=issues, counts=dict(counts),
                                         items=items),
            "status": "completed"}
