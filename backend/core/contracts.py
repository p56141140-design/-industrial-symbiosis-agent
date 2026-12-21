"""跨模組交接格式（模組之間的正式交接單）。

規則：
- 只放「會被其他模組用到」的格式；模組自己內部用的格式放在模組內的 schemas.py
- 每項結論都要附來源（Source），供模組 ⑥ 檢查；改動這裡會影響其他模組，要小心
- 數字只能來自 backend/tools/ 的計算（來源類型 tool_calculation），不讓 LLM 自己算
- 假設值的來源類型一律標 placeholder

開單時建立必要資訊 RequiredInfo（① 補齊）、③ 交出 TechFeasibilityResult、⑥ 交出 GroundingReport。
"""
from typing import Literal

from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# 來源（所有模組共用）
# ---------------------------------------------------------------------------

SourceType = Literal[
    "case_db",
    "regulation",
    "tool_calculation",
    "placeholder",
    "user_provided",
    "llm_inference",
    "web_search",
]

SOURCE_TYPE_LABELS: dict[str, str] = {
    "case_db": "案例庫",
    "regulation": "法規",
    "tool_calculation": "工具計算",
    "placeholder": "假設值／樣本資料",
    "user_provided": "使用者提供",
    "llm_inference": "LLM 推論（無直接資料依據）",
    "web_search": "網路搜尋（政府、期刊、學術平台、臺灣法人／基金會網站）",
}


# 模組 ⑥ 對每條證據（與用途）的判斷（子專案 2 追加；docs/建置紀錄/模組6建置.md G2、G3）：
# 全文無法取得＝摘要找不到依據、需要的全文有抓不到的（「不支持」只在看過所有相關全文後才下）
EvidenceCheck = Literal["支持", "不支持", "全文無法取得"]


class Source(BaseModel):
    source_type: SourceType = Field(description="來源類型，見 SOURCE_TYPE_LABELS")
    reference: str = Field(min_length=1, description="出處：資料表與列編號、法規條號、文件編號、工具函式名稱等，讓 ⑥ 能回頭查證")
    excerpt: str | None = Field(default=None, description="原文摘錄（選填）")
    claim: str | None = Field(default=None, description="這筆來源支持理由中的哪一句（選填）")
    check: EvidenceCheck | None = Field(default=None, description="模組 ⑥ 對這筆來源的判斷；沒有檢查時為 None")

    @property
    def is_placeholder(self) -> bool:
        return self.source_type == "placeholder"

    @property
    def is_llm_inference(self) -> bool:
        return self.source_type == "llm_inference"

    @property
    def is_web_search(self) -> bool:
        return self.source_type == "web_search"

    @model_validator(mode="after")
    def _web_search_needs_url(self):
        if self.source_type == "web_search" and not self.reference.startswith(("http://", "https://")):
            raise ValueError("來源類型 web_search 的 reference 必須是網址")
        return self


# ---------------------------------------------------------------------------
# 必要資訊（模組 ③ 的輸入：開單時由前端選的代碼與製程別建立，模組 1 補齊）
# ---------------------------------------------------------------------------

REQUIRED_FIELDS: tuple[str, ...] = ("waste_code", "process_code")

# 選填描述：缺了不會讓流程停下來，③ 看到「（無資料）」
DESCRIPTIVE_FIELDS: tuple[str, ...] = ("description", "process_name", "composition", "current_handling", "properties",
                                       "quantity_note")
WasteField = Literal["waste_code", "process_code",
                     "description", "process_name", "composition", "current_handling", "properties", "quantity_note"]


class ReusePlan(BaseModel):
    """模組 ① → ④（情境 3）：使用者評估中的再利用方式，④ 依此檢查法規。"""
    planned_tech: str = Field(min_length=1, description="預計使用的技術")
    product_use: str = Field(min_length=1, description="再利用產品的用途")


class WasteRequiredInfo(BaseModel):
    """一個「廢棄物代碼 × 製程別代碼」的資料（模組 ③ 的輸入）：
    必要項（REQUIRED_FIELDS）＋選填描述（DESCRIPTIVE_FIELDS）；模組 1 依情境訪談填入選填描述。"""
    # --- 必要 ---
    waste_code: str | None = Field(default=None, description="台灣廢棄物代碼")
    process_code: str | None = Field(
        default=None, pattern=r"^\d{6}$",
        description="製程別代碼：6 位數字串（代碼.xlsx 的製程代碼，補足開頭的 0，見 core/process_codes.py）",
    )
    # --- 選填描述 ---
    description: str | None = Field(
        default=None,
        description="廢棄物詳細說明；模組 1 目前寫入行業別",
    )
    process_name: str | None = Field(
        default=None,
        description="申報的製程別名稱，例如：積體電路製造程序之廢水處理程序；"
                    "比代碼表的製程名稱（370001 廢水處理程序）更細",
    )
    composition: str | None = Field(default=None, description="物理狀態與主要成分，例如：PP、ABS 邊料，固態")
    current_handling: str | None = Field(default=None, description="現況流向，例如：委託清除後焚化")
    properties: str | None = Field(default=None, description="已知的物化性質，例如含水率、粒徑、是否有害；沒有時由 ③ 上網查")
    quantity_note: str | None = Field(default=None, description="使用者在模組 1 描述的每月產生量（文字，例如：每月約 3 噸）")
    sources: dict[WasteField, list[Source]] = Field(
        default_factory=dict,
        description="每個已填欄位的來源；有填值的欄位（必要或選填）至少要有一筆來源",
    )

    @model_validator(mode="after")
    def _filled_fields_need_sources(self):
        unsourced = [f for f in (*REQUIRED_FIELDS, *DESCRIPTIVE_FIELDS)
                     if getattr(self, f) is not None and not self.sources.get(f)]
        if unsourced:
            raise ValueError(f"以下欄位有值但沒有附來源：{unsourced}")
        return self

class RequiredInfo(BaseModel):
    """一次流程的必要資訊；一個廢棄物代碼一組。"""
    wastes: list[WasteRequiredInfo] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 各模組成果
# ---------------------------------------------------------------------------

# 每個「廢棄物代碼 × 製程別代碼」最多幾項技術（使用者 2026-10-13 由 5 項改為 3 項）
MAX_TECH_PER_CODE = 3
# 不知道取代哪種原物料時填這個值，不硬編
UNKNOWN_MATERIAL = "不確定"
# 模組 ⑥ 對每項技術的來源檢查狀態（子專案 2；docs/建置紀錄/模組6建置.md G2）：
# 通過＝第一次就被來源支持；修正後通過＝修正 agent 修正後被支持；全文無法取得＝摘要找不到依據、全文也抓不到（多為付費期刊）；
# 沒有來源支持＝修正 1 次後仍不支持（保留原本的內容）
GroundingStatus = Literal["通過", "修正後通過", "全文無法取得", "沒有來源支持"]


class TechCandidate(BaseModel):
    """模組 ③ → ④：一項可行技術。"""
    tech_name: str = Field(min_length=1, description="技術名稱，例如：酸溶萃取、高溫燒結")
    application: str = Field(
        min_length=1,
        description="這項技術產出的再利用用途或產品，例如：CLSM 原料、螢石助熔劑替代品；④ 依此查法規",
    )
    replaced_material: str = Field(
        min_length=1,
        description="這項用途取代的原物料；不知道時填「不確定」，不硬編",
    )
    reason: str = Field(min_length=1, description="理由")
    sources: list[Source] = Field(min_length=1, description="至少一筆來源")
    grounding: GroundingStatus | None = Field(default=None, description="模組 ⑥ 的來源檢查狀態；沒有檢查時為 None")
    application_check: EvidenceCheck | None = Field(default=None, description="模組 ⑥ 對用途的判斷；沒有檢查時為 None")


class CodeTechResult(BaseModel):
    """一個「廢棄物代碼 × 製程別代碼」的可行技術清單（③④ 讀取交接單後逐代碼處理，結果依「代碼 × 製程」分開存放）。"""
    waste_code: str = Field(min_length=1, description="台灣廢棄物代碼")
    process_code: str | None = Field(
        default=None, pattern=r"^\d{6}$",
        description="製程別代碼（6 位數字串）；None 表示必要資訊缺製程別",
    )
    description: str | None = Field(
        default=None,
        description="廢棄物詳細說明（取自必要資訊）；同一代碼、同一製程底下有不同廢棄物時用來區分",
    )
    candidates: list[TechCandidate] = Field(default_factory=list, max_length=MAX_TECH_PER_CODE)


class TechFeasibilityResult(BaseModel):
    """模組 ③ 的成果（多 agent 辯論）：逐代碼的可行技術清單。"""
    results: list[CodeTechResult] = Field(default_factory=list)

    def for_code(self, waste_code: str) -> list[CodeTechResult]:
        """某個廢棄物代碼底下的所有結果（每個「代碼 × 製程」一份）；沒有評估這個代碼時回傳空清單。"""
        return [r for r in self.results if r.waste_code == waste_code]


# 模組 ④ 的結論標示：只代表條文比對結果，不是個案的法律判斷（選擇順序寫在 ④ 的 sop/regulation.md）
# 使用者角色（前端選）：工廠＝廢棄物產源；再利用機構＝收受廢棄物再利用的機構。只影響 ④ 查法規的角度
UserRole = Literal["factory", "reuse_org"]

RegulationVerdict = Literal["未見明顯牴觸", "可能觸法，需人工確認", "相關子法未收錄或有待確認", "依據不足"]
# ⑥ 對 ④ 每一項的來源狀態：通過＝第一次就有引用資料庫裡的條文；退回後通過＝退回 ④ 重新確認後才有；
# 沒有來源支持＝退回 1 次後仍沒有
RegulationGrounding = Literal["通過", "退回後通過", "沒有來源支持"]


class RegulationFinding(BaseModel):
    """模組 ④ → ⑥：一項「代碼 × 技術 × 產品用途」的法規檢查結果。"""
    waste_code: str = Field(min_length=1, description="台灣廢棄物代碼")
    tech_name: str = Field(min_length=1, description="檢查的技術")
    product_use: str = Field(min_length=1, description="再利用產品的用途")
    verdict: RegulationVerdict = Field(description="結論標示（條文比對結果，不是法律判斷）")
    reasons: list[str] = Field(min_length=1, description="判斷的原因，條列；每點註明法規名稱與條號")
    questions: list[str] = Field(default_factory=list, max_length=3,
                                 description="需要業者回答才能判斷的事，寫成可以直接問業者的問句；沒有就留空")
    authority: str = Field(min_length=1, description="負責的主管機關（例如目的事業主管機關）；查不到寫「未查到」")
    applicable_item: str = Field(min_length=1, description="這項產品適合法條中哪一個再利用項目與產品規定（例如附表編號與用途限制）；查不到寫「未查到」")
    procedure: str = Field(min_length=1, description="申請流程（公告再利用、許可再利用或個案再利用的步驟）；查不到寫「未查到」")
    effective: str = Field(min_length=1, description="相關條文現在是否已施行；尚未施行時寫出施行日")
    sources: list[Source] = Field(default_factory=list,
                                  description="引用的法規原文段落（regulation）；由程式依 agent 讀過的原文補上")
    grounding: RegulationGrounding | None = Field(default=None, description="模組 ⑥ 的來源狀態；沒有檢查時為 None")
    grounding_reason: str | None = Field(default=None, description="⑥ 判不通過的原因（哪個來源不符合、為什麼）")


class RegulationCheckResult(BaseModel):
    """模組 ④ 的成果：每項的法規檢查。"""
    findings: list[RegulationFinding] = Field(default_factory=list)


class GroundingItem(BaseModel):
    """⑥ 對一項的來源判斷（前端在對話框逐項呈現）。"""
    module: Literal["m3", "m4"] = Field(description="m3＝技術來源；m4＝法規來源")
    waste_code: str
    title: str = Field(description="技術與用途，例如：高溫燒結（CLSM 原料）")
    status: str = Field(description="來源狀態；沒有檢查時為「未檢查」")
    reason: str | None = Field(default=None, description="不通過的原因")


class GroundingReport(BaseModel):
    """模組 ⑥ 的成果：彙整各站來源檢查的狀態（docs/建置紀錄/模組6建置.md G5）。"""
    outcome: Literal["通過", "需人工確認", "不通過"] = Field(
        description="通過＝每項都有來源支持；需人工確認＝沒有「沒有來源支持」的項目，但有全文無法取得或未檢查的；"
                    "不通過＝有「沒有來源支持」的項目，或沒有任何項目")
    summary: str = Field(min_length=1)
    issues: list[str] = Field(default_factory=list, description="沒通過（含未檢查）的項目")
    counts: dict[str, int] = Field(default_factory=dict, description="各檢查狀態的項目數")
    items: list[GroundingItem] = Field(default_factory=list, description="每一項的來源判斷")
