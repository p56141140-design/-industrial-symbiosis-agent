"""模組 6 專屬設定（繼承 core/config.py 的共用 Settings）。All values overridable via environment variables.

設計見 docs/建置紀錄/模組6建置.md（子專案 2：⑥ 來源確認）。
"""
import os

from core.config import Settings as CoreSettings


class Settings(CoreSettings):

    # --- ⑥ 判斷來源是否支持的模型：和 eval 評分器相同（使用者 2026-10-24 決定）；上線時沒有 eval 的設定，所以另設一個 ---
    M6_JUDGE_MODEL: str = os.getenv("M6_JUDGE_MODEL",
                                    os.getenv("EVAL_JUDGE_MODEL", "openrouter:google/gemini-3.1-pro-preview"))

    # --- 修正 agent：三個版本共用，和 ⑥ 不同家（避免驗收時放過自家寫的修正）；每題搜尋 3 次（關鍵說法先搜尋補來源、找不到才刪改），同一題要修的項目共用 ---
    M6_REPAIR_MODEL: str = os.getenv("M6_REPAIR_MODEL", "openrouter:anthropic/claude-sonnet-5.5")
    M6_REPAIR_SEARCHES: int = int(os.getenv("M6_REPAIR_SEARCHES", "3"))

    # --- 引句（與 ⑥ 列出的未附證據句子）正規化後至少幾個字：只有空白的引句會變成空字串、任何摘要都「找得到」，
    # 太短的也一樣沒有意義（quotes.py、judge.py）---
    M6_MIN_QUOTE_CHARS: int = int(os.getenv("M6_MIN_QUOTE_CHARS", "6"))

    # --- 全文後備：切段長度、每項挑幾段給 ⑥；全文去空白後少於這個字數視同抓不到 ---
    M6_CHUNK_CHARS: int = int(os.getenv("M6_CHUNK_CHARS", "800"))
    M6_PASSAGES: int = int(os.getenv("M6_PASSAGES", "3"))
    M6_MIN_FULLTEXT_CHARS: int = int(os.getenv("M6_MIN_FULLTEXT_CHARS", "200"))


settings = Settings()
