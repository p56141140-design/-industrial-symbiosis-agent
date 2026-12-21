"""工單（一次流程從頭到尾帶著走的資料夾）。

- route 站寫入情境與模組清單（停靠表）
- graph.py 的每一站讀取工單、把自己的成果放回工單
- 流程暫停（interrupt）時，整份工單由 LangGraph checkpointer 存檔
  （存 PostgreSQL `langgraph` schema；單元測試用記憶體）

工單本身用 TypedDict（每站只回傳自己改動的欄位）；裡面的模組成果用
core/contracts.py 的 pydantic 格式，交接時自動檢查。
"""
from typing import Literal, TypedDict

from core.contracts import (
    GroundingReport, RegulationCheckResult, RequiredInfo, ReusePlan, Source, TechFeasibilityResult, UserRole,
    WasteRequiredInfo,
)

Scenario = Literal[1, 2, 3]
ModuleId = Literal["m1", "m3", "m4", "m6"]
RunStatus = Literal["running", "waiting_user", "completed", "failed"]
M1Stage = Literal["collecting", "confirming", "ended"]


class M1DialogueState(TypedDict):
    """模組 1 的訪談狀態（見 modules/m1_requirement/interview.py），由 LangGraph checkpointer 隨工單存檔。"""
    stage: M1Stage
    scenario: Scenario
    codes: list[str]             # 訪談涵蓋的廢棄物代碼（前端選的）
    answers: dict[str, str | None]   # slot → 答案；「不知道」為 None
    asks: dict[str, int]         # slot → 已問幾次仍沒答到
    reply: str                   # 這一輪要顯示給使用者的回覆


class PipelineState(TypedDict, total=False):
    # --- 基本資料（api.py 開工單時填入）---
    run_id: str
    user_id: str
    question: str                # 使用者的第一句話：route agent 依此判斷情境
    selected_codes: list[str]    # 前端選的廢棄物代碼（可多選）
    industry_code: str           # 前端選的行業別代碼（套用到每個代碼）
    process_code: str            # 前端選的製程別代碼（套用到每個代碼）；再利用機構填的是廢棄物產源的
    user_role: UserRole          # 使用者角色：只影響 ④ 查法規的角度
    status: RunStatus

    # --- 路線（route 站填入）---
    scenario: Scenario
    route_reason: str            # route agent 判斷情境的理由（顯示給使用者）
    module_plan: list[ModuleId]

    # --- 模組 1 訪談草稿（只有模組 1 讀寫；只在啟用模組 1 時才會出現）---
    m1: M1DialogueState

    # --- 各模組成果（交接單，格式見 core/contracts.py；沒停靠的站不會出現）---
    # 必要資訊：開單時由前端選的代碼與製程別建立，① 訪談後補上成分、產量等；③ 只讀這一份
    required_info: RequiredInfo
    reuse_plans: dict[str, ReusePlan]   # 情境 3：代碼 → 使用者評估中的再利用方式（① 交給 ④）
    tech_feasibility: TechFeasibilityResult
    regulation: RegulationCheckResult
    # ④ 向業者釐清（只有第一次判斷有待確認問題時才出現）：
    # {"round": 第幾輪, "questions"／"answers": 這一輪的題目與回答, "history": 每輪的問與答, "asked": 前幾輪問過的題目,
    #  "first": 第一次判斷, "keep": 這一輪全部不知道時保留的結果（上一次判斷）,
    #  "errors": 上一次判斷的錯誤（保留上一次判斷時才放進 errors）}
    # 完成時寫進 result.json，不送前端
    m4_clarify: dict
    grounding: GroundingReport

    # --- 執行紀錄 ---
    errors: list[str]
    # LLM 的過程紀錄（站 → 紀錄；③ 每個代碼的辯論、搜尋與 ⑥ 檢查，④ 每項與 agent 的完整對話）：
    # 完成時寫成 trace.json 供人檢視，不交給前端；每站只加自己的那一格，不蓋掉別站的
    trace: dict


def _selected_info(codes: list[str], process_code: str) -> RequiredInfo:
    """前端選的代碼與製程別就是必要資訊的起點，來源標「使用者提供」。"""
    src = [Source(source_type="user_provided", reference="前端選單")]
    return RequiredInfo(wastes=[
        WasteRequiredInfo(waste_code=c, process_code=process_code, sources={"waste_code": src, "process_code": src})
        for c in codes
    ])


def new_pipeline_state(
    run_id: str, user_id: str, question: str, selected_codes: list[str], industry_code: str, process_code: str,
    user_role: UserRole = "factory",
) -> PipelineState:
    """開一張新工單：只填基本資料，情境與路線由 route 站填入。"""
    state = PipelineState(
        run_id=run_id,
        user_id=user_id,
        question=question,
        selected_codes=list(selected_codes),
        industry_code=industry_code,
        process_code=process_code,
        user_role=user_role,
        status="running",
        module_plan=[],
        required_info=_selected_info(selected_codes, process_code),
        errors=[],
    )
    return state
