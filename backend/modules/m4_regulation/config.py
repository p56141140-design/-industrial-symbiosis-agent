"""模組 4 專屬設定（繼承 core/config.py 的共用 Settings），都可用環境變數覆寫。"""
import os
from pathlib import Path

from core.config import Settings as CoreSettings


class Settings(CoreSettings):
    LAW_WIKI_DIR: str = os.getenv("LAW_WIKI_DIR", str(Path(__file__).resolve().parents[3] / "data" / "law_wiki"))
    M4_TOOL_LIMIT: int = int(os.getenv("M4_TOOL_LIMIT", "15"))        # 每項檢查的查閱次數上限（四個工具共用）
    M4_PAGE_CHARS: int = int(os.getenv("M4_PAGE_CHARS", "6000"))      # 一頁／一段原文最多給 agent 幾字（目錄不截）
    M4_GREP_HITS: int = int(os.getenv("M4_GREP_HITS", "15"))          # 關鍵字搜尋最多列幾頁
    M4_CONCURRENCY: int = int(os.getenv("M4_CONCURRENCY", "4"))       # 同時檢查幾項
    M4_ATTEMPT_TIMEOUT_SEC: float = float(os.getenv("M4_ATTEMPT_TIMEOUT_SEC", "60"))   # 單一廠商一次呼叫
    M4_ITEM_TIMEOUT_SEC: float = float(os.getenv("M4_ITEM_TIMEOUT_SEC", "180"))        # 一項檢查（含備援、多次查閱）
    M4_MAX_QUESTIONS: int = int(os.getenv("M4_MAX_QUESTIONS", "3"))   # 每輪向業者釐清的題數上限
    M4_CLARIFY_ROUNDS: int = int(os.getenv("M4_CLARIFY_ROUNDS", "2"))  # 最多釐清幾輪（每輪問完重新判斷一次）
    # 輸出長度（字數不算只放法條的括號）：業者看到法條就不想看，所以先講缺什麼資料或前提，法條放括號
    M4_MAX_REASONS: int = int(os.getenv("M4_MAX_REASONS", "3"))            # 原因最多幾點（程式截斷）
    M4_REASON_CHARS: int = int(os.getenv("M4_REASON_CHARS", "40"))          # 缺資料的原因（含「才能判斷」）
    M4_NOTE_CHARS: int = int(os.getenv("M4_NOTE_CHARS", "30"))              # 其他原因（一段說明）
    M4_DETAIL_CHARS: int = int(os.getenv("M4_DETAIL_CHARS", "40"))          # 補充說明每段
    M4_QUESTION_CHARS: int = int(os.getenv("M4_QUESTION_CHARS", "60"))      # 每題待確認問題
    M4_LENGTH_RETRIES: int = int(os.getenv("M4_LENGTH_RETRIES", "2"))       # 超過字數退回重寫的次數，最後一次照收
    M4_QUESTION_TIMEOUT_SEC: float = float(os.getenv("M4_QUESTION_TIMEOUT_SEC", "60"))  # 合併問題的 agent


# 業者回答這些字詞（去掉空白與標點後完全相同）視為「不知道」；全部不知道就保留第一次判斷
M4_UNKNOWN_WORDS = ("不知道", "不清楚", "不確定", "不曉得", "沒有資料")


settings = Settings()
