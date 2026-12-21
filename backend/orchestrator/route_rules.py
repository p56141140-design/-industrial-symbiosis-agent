"""停靠表：情境 → 這一班車要停的模組清單（情境由 route agent 判斷，見 route_agent.py）。

- 情境 1「有廢棄物、不知道怎麼辦」、情境 2「找再利用技術」：① → ③ → ④ → ⑥
- 情境 3「評估中的技術有沒有法規風險」：① → ④ → ⑥
- 三種情境都停 ①，差別在 ① 要問哪些子項（field_schema.SCENARIO_SUB_ITEMS）
"""
from orchestrator.state import ModuleId, Scenario

# 固定站序（graph.py 依此順序前進）
ROAD: tuple[ModuleId, ...] = ("m1", "m3", "m4", "m6")

SCENARIO_MODULES: dict[int, tuple[ModuleId, ...]] = {
    1: ("m1", "m3", "m4", "m6"),
    2: ("m1", "m3", "m4", "m6"),
    3: ("m1", "m4", "m6"),
}


def plan_modules(scenario: Scenario) -> list[ModuleId]:
    """回傳依固定站序排好的模組清單。"""
    if scenario not in SCENARIO_MODULES:
        raise ValueError(f"未知的情境：{scenario}（只接受 1～3）")
    return list(SCENARIO_MODULES[scenario])
