"""模組 1 內部格式：擷取 agent 的輸出（欄位說明會送給 LLM，維持英文）。"""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class SubItemAnswer(BaseModel):
    sub_item_id: str = Field(description="這個回答屬於哪個子項（[子項] 列出的 id 之一）")
    status: Literal["answered", "unknown"] = Field(
        description="有回答就是 answered，再短、再粗略都算，「沒有／不需要」也是；"
                    "只有使用者說不知道或不確定時才是 unknown")
    value: str | None = Field(default=None, description="只在 answered 時填：該子項完整、最新的回答，簡短、照使用者的意思寫"
                                                     "（補充＝已記錄的回答＋新細節；更正＝只寫新的內容）")
    waste_code: str | None = Field(default=None, description="逐代碼的子項：這個回答講的廢棄物代碼；看不出來就填 null")


class AgentResult(BaseModel):
    answers: list[SubItemAnswer] = Field(default_factory=list, description="這則訊息回答到的子項，每個子項一筆")

    @field_validator("answers", mode="before")
    @classmethod
    def _null_to_empty(cls, v):
        # LLM 偶爾對清單欄位輸出 null 而不是 []，不擋下來這一輪就會失敗
        return [] if v is None else v
