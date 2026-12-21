"""模組 1 專屬設定（繼承 core/config.py 的共用 Settings）；每個值都可以用環境變數覆寫。"""
import os

from core.config import Settings as CoreSettings


class Settings(CoreSettings):
    # 同一題最多問幾次（含第一次）；問滿仍沒答到就記成「不知道」往下一題
    M1_MAX_ASKS_PER_SLOT: int = int(os.getenv("M1_MAX_ASKS_PER_SLOT", "2"))


settings = Settings()
