"""模組 4 內部使用的格式（跨模組的交接格式在 core/contracts.py）。"""
import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field, field_validator

from core.contracts import RegulationVerdict, UserRole
from modules.m4_regulation.config import settings
from modules.m4_regulation.wiki import Wiki


_OPEN, _CLOSE = "（(", "）)"
# 括號裡有這些字才算法條（「第3條」「附表編號三十八」）；只有法條可以放括號、不算字數
_CITATION = re.compile(r"條|編號")


def _strip_citations(text: str) -> str:
    """拿掉放法條的括號（全形、半形可混用，括號裡還有括號時看最外層）。
    括號裡不是法條就照算（括號本身也算），避免把長說明塞進括號規避字數；沒有閉合的括號照算。"""
    out, group, depth = [], [], 0
    for ch in text:
        if ch in _OPEN:
            depth += 1
        if depth:
            group.append(ch)
        else:
            out.append(ch)
        if ch in _CLOSE and depth:
            depth -= 1
            if not depth:
                content = "".join(group)
                if not _CITATION.search(content):
                    out.append(content)
                group = []
    return "".join(out + group)


def visible_len(text: str) -> int:
    """業者實際要讀的字數：放法條的括號不算，空白也不算。"""
    return len(re.sub(r"\s", "", _strip_citations(text or "")))


def reason_limit(reason: str) -> int:
    """缺資料的原因（「需要…才能判斷：…」）上限較寬，其他原因是一段簡短說明。"""
    return settings.M4_REASON_CHARS if "才能判斷" in _strip_citations(reason) else settings.M4_NOTE_CHARS


class MergedQuestions(BaseModel):
    """合併各項的待確認問題（question_agent 的輸出）。"""
    questions: list[str] = Field(description="合併語意重複後要問業者的問題，依重要性排序；都和前幾輪問過的意思相同時為空清單")


class RegulationAssessment(BaseModel):
    """法規 agent 的輸出；引用由程式比對讀過的原文後才轉成 Source。"""
    verdict: RegulationVerdict = Field(description="結論標示（只代表條文比對結果，不是法律判斷）")
    reasons: list[str] = Field(min_length=1, description="判斷的原因，條列；每點註明法規名稱與條號")
    questions: list[str] = Field(default_factory=list,
                                 description="需要業者回答才能判斷的事，寫成可以直接問業者的問句；沒有就留空")
    authority: str = Field(min_length=1, description="負責的主管機關（例如目的事業主管機關）；查不到寫「未查到」")
    applicable_item: str = Field(min_length=1, description="這項產品適合法條中哪一個再利用項目與產品規定（例如附表編號與用途限制）；查不到寫「未查到」")
    procedure: str = Field(min_length=1, description="申請流程（公告再利用、許可再利用或個案再利用的步驟）；查不到寫「未查到」")
    effective: str = Field(min_length=1, description="相關條文現在是否已施行；尚未施行時寫出施行日")
    cited_refs: list[str] = Field(default_factory=list,
                                  description="實際使用的原文連結，格式 <法規>_原文#<段落標題>，只能列用 read_raw 讀過的")

    @field_validator("questions")
    @classmethod
    def _cap_questions(cls, v: list[str]) -> list[str]:
        # 題數上限由程式截斷，不當成輸出錯誤（否則整項會變成「法規檢查失敗」）
        return v[:settings.M4_MAX_QUESTIONS]

    @field_validator("reasons")
    @classmethod
    def _cap_reasons(cls, v: list[str]) -> list[str]:
        return v[:settings.M4_MAX_REASONS]

    def too_long(self) -> list[str]:
        """超過字數的欄位說明（給 agent 重寫用）；都符合就是空的。"""
        problems = []
        for i, r in enumerate(self.reasons, 1):
            limit = reason_limit(r)
            if visible_len(r) > limit:
                problems.append(f"reasons 第 {i} 點 {visible_len(r)} 字，上限 {limit} 字")
        for i, q in enumerate(self.questions, 1):
            if visible_len(q) > settings.M4_QUESTION_CHARS:
                problems.append(f"questions 第 {i} 題 {visible_len(q)} 字，上限 {settings.M4_QUESTION_CHARS} 字（每題只問一件事）")
        for name in ("authority", "applicable_item", "procedure", "effective"):
            n = visible_len(getattr(self, name))
            if n > settings.M4_DETAIL_CHARS:
                problems.append(f"{name} {n} 字，上限 {settings.M4_DETAIL_CHARS} 字")
        return problems


@dataclass
class RegulationQuery:
    """一項要檢查的「代碼 × 技術 × 產品用途」。"""
    waste_code: str
    waste_name: str
    properties: str | None
    industry_name: str
    process_name: str
    tech_name: str
    product_use: str
    user_role: UserRole = "factory"
    clarify: str = ""            # 重新判斷時：業者對釐清問題的回答（問與答），第一次判斷是空的


@dataclass
class M4Deps:
    wiki: Wiki
    calls: int = 0
    read: dict[str, str] = field(default_factory=dict)   # 這一項讀過的原文：標準化連結 → 段落
