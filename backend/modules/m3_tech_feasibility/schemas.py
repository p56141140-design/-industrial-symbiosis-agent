"""模組 3 內部使用的格式（跨模組的交接格式在 core/contracts.py）。"""
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from core.contracts import MAX_TECH_PER_CODE
from tools.web_search import SearchBudget, SearchFn, SearchLog, tavily_search


class WasteInput(BaseModel):
    """一個「廢棄物代碼 × 製程別代碼」交給 agent 的資料：取自工單的必要資訊 required_info。
    沒有資料的欄位為 None，提示詞寫「（無資料）」。"""
    waste_code: str
    waste_name: str | None = None        # 代碼表的廢棄物名稱
    description: str | None = None       # 廢棄物詳細說明（① 目前寫入行業別）
    process_code: str | None = None
    process_name: str | None = None      # 製程別名稱；沒有時用代碼表的製程名稱
    composition: str | None = None
    quantity_text: str | None = None
    current_handling: str | None = None
    properties: str | None = None      # 已知物化性質
    cases: list[str] = []              # 同代碼的再利用案例（cases.py），一筆一行


class Evidence(BaseModel):
    """一句一證（子專案 2）：理由中的一句說法，附支持它的網址與摘要中的原文引句（逐字）。"""
    claim: str = Field(min_length=1, description="理由中的一句說法")
    url: str = Field(min_length=1, description="支持這句說法的網址，只能是這次搜尋結果中出現的網址")
    quote: str = Field(min_length=1, description="從該網址的搜尋摘要逐字抄下、支持這句說法的原文")


def dedup_evidence(evidence: list[Evidence]) -> list[Evidence]:
    """依（網址, 引句, 說法）去重，保留第一次出現的順序；同一段引句支持兩句不同說法時兩筆都留，⑥ 才會分別判斷。"""
    seen, out = set(), []
    for e in evidence:
        if (e.url, e.quote, e.claim) not in seen:
            seen.add((e.url, e.quote, e.claim))
            out.append(e)
    return out


class ProposedTech(BaseModel):
    """agent 提出的一項技術。來源（Source）不由 LLM 產生，由程式依 evidence 與搜尋紀錄補上。"""
    tech_name: str = Field(min_length=1, description="處理或再利用技術的名稱，例如：乾燥後造粒、酸溶萃取")
    application: str = Field(min_length=1, description="這項技術產出的再利用用途或產品，寫具體的用途名稱")
    replaced_material: str = Field(
        min_length=1, description="這項用途取代的原物料，例如某種天然礦物或化學品；不知道時填「不確定」")
    reason: str = Field(min_length=1, description="一到兩句理由：連到這項廢棄物的成分、來源製程或特性")
    evidence: list[Evidence] = Field(
        default_factory=list,
        description="理由的每一句說法各一筆證據（說法、網址、摘要中的原文引句）；找不到依據的說法不要寫")

    @property
    def source_urls(self) -> list[str]:
        """證據的網址（去重、保持順序）。"""
        return list(dict.fromkeys(e.url for e in self.evidence))


@dataclass
class RunStats:
    """一次執行的成本紀錄：每呼叫一次 LLM 就累加。"""
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    models: list[str] = field(default_factory=list)            # 實際回答的模型
    role_tokens: dict[str, int] = field(default_factory=dict)  # 角色 -> token 數（輸入＋輸出）
    role_input_tokens: dict[str, int] = field(default_factory=dict)   # 角色 -> 輸入 token 數（依單價算花費用）
    role_output_tokens: dict[str, int] = field(default_factory=dict)  # 角色 -> 輸出 token 數
    searches: int = 0                                          # 網路搜尋次數

    def add(self, usage, model_name: str | None, seconds: float, role: str | None = None) -> None:
        self.requests += usage.requests or 0
        self.input_tokens += usage.input_tokens or 0
        self.output_tokens += usage.output_tokens or 0
        self.seconds += seconds
        if model_name and model_name not in self.models:
            self.models.append(model_name)
        if role:
            inp, out = usage.input_tokens or 0, usage.output_tokens or 0
            self.role_input_tokens[role] = self.role_input_tokens.get(role, 0) + inp
            self.role_output_tokens[role] = self.role_output_tokens.get(role, 0) + out
            self.role_tokens[role] = self.role_tokens.get(role, 0) + inp + out

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def snapshot(self) -> dict[str, tuple[int, int]]:
        """目前每個角色累計的（輸入, 輸出）token；退回前後各取一次相減，得到退回階段的成本。"""
        roles = self.role_input_tokens.keys() | self.role_output_tokens.keys()
        return {r: (self.role_input_tokens.get(r, 0), self.role_output_tokens.get(r, 0)) for r in roles}


@dataclass
class M3Deps:
    """agent 執行時帶的資料（pydantic-ai 的 deps）：角色、搜尋次數、搜尋紀錄、搜尋函式（測試換成假的）、
    manager 可選的提案編號。"""
    role: str
    budget: SearchBudget
    log: SearchLog
    search: SearchFn = tavily_search
    allowed_ids: set[str] = field(default_factory=set)
    evidence_counts: dict[int, int] = field(default_factory=dict)   # ⑥ 用：每項有幾條證據（逐條判斷的驗證）
    reasons: dict[int, str] = field(default_factory=dict)          # ⑥ 用：每項的理由（未附證據的句子要出自理由）


@dataclass
class CodeTrace:
    """一個代碼的執行紀錄（eval 寫進 debate_log.md）：搜尋紀錄、辯論每輪每個角色的輸出，
    每次失敗（退件）的紀錄 {round, role, attempt, error}（agents.run_role 寫入；重試後成功的也記），
    以及質疑輪刪除的提案 {round, role, id, application, reason}（debate.find_removals；只供人檢視，不給 manager）。
    """
    log: SearchLog = field(default_factory=SearchLog)
    transcript: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    removals: list[dict] = field(default_factory=list)
    grounding: list[dict] = field(default_factory=list)   # 模組 ⑥ 每項的檢查紀錄（m6_grounding/check.py；eval 與校準表用）
    # ⑥ 退回 ③（returns.py）：第一次的提案（⑥ 之前，ProposedTech.model_dump()），以及退回的紀錄（沒有退回時 None）
    proposed: list[dict] = field(default_factory=list)
    returns: dict | None = None

    def say(self, round_no: int | str, role: str, output: BaseModel) -> None:
        """記一則發言（輪次、角色、輸出的 JSON）。"""
        self.transcript.append({"round": round_no, "role": role, "text": output.model_dump_json(indent=2)})

    def failure_log(self, round_no: int) -> dict:
        """交給 run_role 的失敗紀錄參數：失敗寫進 failures，輪次與發言紀錄相同。"""
        return {"failures": self.failures, "round_no": round_no}


# ---------------------------------------------------------------------------
# 辯論各角色的輸出；docs/建置紀錄/模組3建置.md F4 的 4C
# ---------------------------------------------------------------------------

class Fact(BaseModel):
    item: str = Field(min_length=1, description="事實的項目，例如：主要成分、含水率、物理狀態")
    content: str = Field(min_length=1, description="內容；推想的寫明是推想")
    inferred: bool = Field(default=False, description="是否為推想（沒有資料依據）")
    source_urls: list[str] = Field(default_factory=list, description="搜尋結果中支持這項事實的網址；沒有就留空")


class FactSheet(BaseModel):
    """waste_agent 整理的廢棄物事實（固定格式，之後每一輪都交給所有角色）。"""
    facts: list[Fact] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list, description="查過仍無法取得的資料")


class ProposalList(BaseModel):
    """tech_agent、consultant 各自提案（彼此看不到）。"""
    proposals: list[ProposedTech] = Field(default_factory=list, max_length=MAX_TECH_PER_CODE)


class Critique(BaseModel):
    target: str = Field(min_length=1, description="質疑的提案編號，例如 T1、C2")
    comment: str = Field(min_length=1, description="一到兩句質疑或核對意見")


class RevisedTech(ProposedTech):
    """質疑輪重寫的一項提案：based_on 指向自己上一輪的提案編號，程式據此把原提案的來源網址帶過來。"""
    based_on: str | None = Field(
        default=None, description="這項修正或保留自你上一輪的哪個提案編號（例如 T1）；新增的提案留空")


class Removal(BaseModel):
    """質疑輪刪除自己上一輪的一項提案，以及刪除的理由。"""
    id: str = Field(description="刪除的提案編號（只能是你自己的，例如 T1）")
    reason: str = Field(description="刪除的理由，一到兩句")


class ProposerRound(BaseModel):
    """提案者在一輪質疑中的輸出：對別人的質疑、修正後自己的完整提案清單，以及刪除的提案與理由。"""
    critiques: list[Critique] = Field(default_factory=list)
    proposals: list[RevisedTech] = Field(default_factory=list, max_length=MAX_TECH_PER_CODE,
                                         description="修正或補充後，你自己的完整提案清單")
    # 選填：漏寫時不退件，程式在紀錄標「未說明理由」（使用者 2026-10-20 決定，避免增加格式失敗）
    removed: list[Removal] = Field(default_factory=list, description="這一輪刪除的你自己的提案，每項寫理由")


class FactCheck(BaseModel):
    """waste_agent 在質疑輪只核對事實，不提出新技術。"""
    critiques: list[Critique] = Field(default_factory=list)


class ManagerDecision(BaseModel):
    """manager 只能從組員的提案中挑選（4C 的 Command）。"""
    selected: list[str] = Field(max_length=MAX_TECH_PER_CODE, description="選入最終清單的提案編號，依可能性由高到低")
    reason: str = Field(min_length=1, description="挑選理由")
