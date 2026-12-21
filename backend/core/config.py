"""所有模組共用的設定；數值的設定是為了避免超過呼叫頻率上限（rate limit）與逾時。
每個值都可以用環境變數覆寫。

這裡只放所有模組共用的設定；模組專屬設定放在各模組自己的 config.py，
以繼承本檔 Settings 的方式擴充（例如 modules/m1_requirement/config.py）。"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

# OpenRouter 的 OpenAI 相容介面網址：LLM（core/llm.py）與 embedding（core/embeddings.py）共用。
# 放在這裡而不是 core/llm.py：只需要 embedding 的程式不必為了一個常數載入各家 LLM 的套件
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class Settings:

    ## 避免超過呼叫頻率上限與逾時
    # --- LLM 廠商的模型 ---
    # GPT、Gemini、Claude 都經 OpenRouter 呼叫（代號是 OpenRouter 的寫法「廠商/模型」，金鑰 OPENROUTER_API_KEY）。
    # 見 計畫 2026-11-11-llm-via-openrouter.md〔已刪除，見 git 歷史〕
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "openai/gpt-6.1-sol")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "google/gemini-3.8-flash")
    ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "anthropic/claude-sonnet-5.5")

    # --- 時間預算 ---
    # LLM_TIMEOUT_INTERACTIVE_SEC：單一廠商一次呼叫的時間上限，超過就換下一家備援。
    # LLM_TIMEOUT_INTERACTIVE_TOTAL_SEC：所有備援加起來的總時間上限。
    LLM_TIMEOUT_INTERACTIVE_SEC: float = float(os.getenv("LLM_TIMEOUT_INTERACTIVE_SEC", "10"))
    LLM_TIMEOUT_INTERACTIVE_TOTAL_SEC: float = float(os.getenv("LLM_TIMEOUT_INTERACTIVE_TOTAL_SEC", "30"))

    # --- 斷路器 ---
    # 廠商在時間上限內沒有回應，就算一次失敗；
    # 連續失敗達 CIRCUIT_BREAKER_FAILURE_THRESHOLD 次就開啟斷路器，冷卻 CIRCUIT_BREAKER_COOLDOWN_SEC 秒後才再呼叫
    CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = int(os.getenv("CIRCUIT_BREAKER_FAILURE_THRESHOLD", "3"))
    CIRCUIT_BREAKER_COOLDOWN_SEC: float = float(os.getenv("CIRCUIT_BREAKER_COOLDOWN_SEC", "60"))

    # 使用者自帶金鑰（core/user_keys.py）：true＝每次請求都要帶使用者的 OpenRouter、Tavily 金鑰，
    # 不用主機環境變數裡的金鑰（部署在雲端主機時）；false＝沒帶時用 .env 的金鑰（本機開發、eval）
    REQUIRE_USER_KEYS: bool = os.getenv("REQUIRE_USER_KEYS", "false").lower() == "true"
    # 同時保留幾把使用者金鑰的連線（每把金鑰一個 OpenRouter 連線、一組斷路器計數）；超過時丟掉最久沒用的
    USER_KEY_CACHE_SIZE: int = int(os.getenv("USER_KEY_CACHE_SIZE", "100"))

    ## 其他設定
    # --- 文字轉向量（embedding）的模型：經 OpenRouter 呼叫（代號是 OpenRouter 的寫法）---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")

    # --- 總結報告 PDF 的中文字型（orchestrator/report.py）---
    # REPORT_FONT_INDEX：.ttc 裡第幾個字型（從 0 起）。微軟正黑體取 0；Linux（Colab）的 NotoSansCJK-Regular.ttc
    # 依序是日、韓、簡中、繁中，取 3（繁體中文）
    REPORT_FONT_PATH: str = os.getenv("REPORT_FONT_PATH", "C:/Windows/Fonts/msjh.ttc")
    REPORT_FONT_INDEX: int = int(os.getenv("REPORT_FONT_INDEX", "0"))

    # --- PostgreSQL ---
    # 一行連線字串，例如 postgresql://帳號:密碼@localhost:5432/資料庫名；
    # 只從 .env 讀取，不設預設值（避免把帳密寫進程式）。未設定時為 None，
    # 由 core/pg_client.py 在真正要連線時報錯。
    DATABASE_URL: str | None = os.getenv("DATABASE_URL")

    # --- 工單存檔保留期限（db_setup/cleanup_checkpoints.py）---
    # 已完成（completed）的流程結果已寫入 outputs/runs/，30 天後刪除；
    # 其他狀態（暫停中、執行中、失敗）7 天後刪除。
    CHECKPOINT_COMPLETED_RETENTION_DAYS: int = int(os.getenv("CHECKPOINT_COMPLETED_RETENTION_DAYS", "30"))
    CHECKPOINT_PAUSED_RETENTION_DAYS: int = int(os.getenv("CHECKPOINT_PAUSED_RETENTION_DAYS", "7"))


settings = Settings()
