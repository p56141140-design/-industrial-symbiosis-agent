"""模組 3 專屬設定（繼承 core/config.py 的共用 Settings）。All values overridable via environment variables.

③ 只用多 agent 辯論（waste、tech、consultant、manager 四個角色，流程見 debate.py）。
"""
import os
from pathlib import Path

from core.config import Settings as CoreSettings
from core.contracts import MAX_TECH_PER_CODE


class Settings(CoreSettings):

    # --- 每個代碼最多提出幾項技術：跟交接格式的上限一致（core/contracts.MAX_TECH_PER_CODE），不開放環境變數覆寫 ---
    M3_MAX_CANDIDATES: int = MAX_TECH_PER_CODE

    # --- 再利用案例（公告、許可再利用）：依代碼篩出放進廢棄物資料，當提案方向的參考 ---
    M3_CASES_PATH: str = os.getenv("M3_CASES_PATH", str(Path(__file__).resolve().parents[3] / "data" / "再利用案例.xlsx"))
    M3_MAX_CASES: int = int(os.getenv("M3_MAX_CASES", "5"))   # 許可再利用最多列幾筆（公告再利用合成一行）

    # --- 每個角色的模型（「廠商:模型」；docs/建置紀錄/模組3建置.md F3～F5 的 4C）---
    # 失敗時同一個模型重試，不換家；可用 .env 覆寫。
    # 換模型降成本（使用者 2026-10-15 決定；計畫 2026-10-15-m3-model-cost.md〔已刪除，見 git 歷史〕）：
    # 原本 Opus 5.5／gpt-5.6-luna／Mistral Large 4／Llama 4 Maverick，辯論每題約 6.7 萬 token、waste 的 Llama 最弱。
    # 不用中國廠商的模型；四個辯論角色盡量來自不同的廠商（目前三家：Anthropic、OpenAI、Google；例外見 waste、consultant）
    # 路徑（2026-11-11；計畫 2026-11-11-llm-via-openrouter.md〔已刪除，見 git 歷史〕）：所有角色都經 OpenRouter；
    # 模型不變，只換路徑（之前 Claude、GPT 直連，Gemini 3.8 Flash 本來就經 OpenRouter）
    M3_MODEL_MANAGER: str = os.getenv("M3_MODEL_MANAGER", "openrouter:anthropic/claude-sonnet-5.5")
    M3_MODEL_TECH: str = os.getenv("M3_MODEL_TECH", "openrouter:openai/gpt-6.1-sol")
    # consultant：Gemini 3.8 Flash（經 OpenRouter；不用 :free 版——有次數限制、資料可能被拿去訓練）。
    # 使用者 2026-10-20 決定（計畫 2026-10-20-m3-debate-tuning.md〔已刪除，見 git 歷史〕 Task 9）：原本的 Nemotron 3 Ultra
    # 在 OpenRouter 上游供應商的共用額度遇到 429 限流，開發集 15 題全部失敗。
    # 例外：與評分器（gemini-3.1-pro-preview）同為 Google
    M3_MODEL_CONSULTANT: str = os.getenv("M3_MODEL_CONSULTANT", "openrouter:google/gemini-3.8-flash")
    # waste：Claude Haiku 5.5（使用者 2026-10-20 決定；計畫 2026-10-20-m3-debate-tuning.md〔已刪除，見 git 歷史〕 Task 8）。
    # 原本的 Gemma 4 26B A4B 在 2026-10-16 開發集 3 題整題失敗；改用的 Mistral Small 2603 在 OpenRouter 共用額度
    # 遇到 429 限流，開發集 15 題全部失敗。例外：waste 與 manager 同為 Anthropic，四個辯論角色只有三家廠商
    # （waste 只整理與核對事實、不提技術、不做決定）；用 Haiku 不用 Sonnet：單價 $0.10／$0.50，約 Sonnet 的 1/20
    M3_MODEL_WASTE: str = os.getenv("M3_MODEL_WASTE", "openrouter:anthropic/claude-haiku-5.5")
    # --- 每個角色的思考強度（pydantic-ai 的統一設定 thinking：minimal／low／medium／high／xhigh）---
    # 空字串＝不設定，用模型預設；可用 .env 的 M3_THINKING_<角色> 覆寫。
    # 經 OpenRouter 時 pydantic-ai 只送 low／medium／high 三級：minimal 會變成 low、xhigh 會變成 high（直連 Anthropic 才保留 xhigh）；
    # 預設只用 medium、high，不受影響
    # consultant、waste 用模型預設
    _THINKING_DEFAULTS = {"manager": "high", "tech": "medium", "consultant": "", "waste": ""}
    M3_THINKING: dict[str, str] = {
        role: os.getenv(f"M3_THINKING_{role.upper()}", default)
        for role, default in _THINKING_DEFAULTS.items()
    }

    # --- 同一個模型最多試幾次（不換家）；每次重試前先等待，預設等斷路器冷卻結束（短暫斷線時不會一路被斷路器擋下）---
    M3_LLM_ATTEMPTS: int = int(os.getenv("M3_LLM_ATTEMPTS", "3"))
    M3_RETRY_WAIT_SEC: float = float(os.getenv("M3_RETRY_WAIT_SEC", str(CoreSettings.CIRCUIT_BREAKER_COOLDOWN_SEC)))

    # --- 每次模型呼叫的時間上限（模組 3 專用）：
    # 辯論角色要寫完整提案，30 秒內寫不完（使用者決定 200 秒）---
    M3_REQUEST_TIMEOUT_SEC: float = float(os.getenv("M3_REQUEST_TIMEOUT_SEC", "200"))

    # --- 每次 agent 執行（含搜尋工具往返）的總時間上限；consultant 給比較長的時間（最初是給先推理再回答的 Grok，之後換模型時保留） ---
    M3_RUN_TOTAL_SEC: float = float(os.getenv("M3_RUN_TOTAL_SEC", "180"))
    M3_RUN_TOTAL_SEC_BY_ROLE: dict[str, float] = {"consultant": float(os.getenv("M3_RUN_TOTAL_SEC_CONSULTANT", "300"))}

    # --- 每次回答最多幾個 token：輸出只是幾項技術的 JSON；OpenRouter 依這個上限預先保留額度，
    # 不設的話有些模型的預設很大（例如之前用過的 Grok 是 65536），額度不足時直接被拒絕（實際只依用量收費）---
    M3_MAX_OUTPUT_TOKENS: int = int(os.getenv("M3_MAX_OUTPUT_TOKENS", "16384"))

    # --- 每題的網路搜尋次數（每題共 6 次；辯論依角色分配，manager 不查；docs/建置紀錄/模組3建置.md F6）---
    # 使用者 2026-10-20 決定：consultant 1 → 2 次（與 tech 相同；它提的實務用途常因沒有來源被 manager 刷掉），
    # 可用 .env 的 M3_SEARCHES_<角色> 覆寫（例如 M3_SEARCHES_TECH=3）；改了就不是基準設定，驗證紀錄要註明
    _SEARCH_QUOTA_DEFAULTS = {"waste": 2, "tech": 2, "consultant": 2}
    M3_SEARCH_QUOTAS: dict[str, int] = {
        role: int(os.getenv(f"M3_SEARCHES_{role.upper()}", str(default)))
        for role, default in _SEARCH_QUOTA_DEFAULTS.items()
    }

    # --- 辯論：互相質疑的輪數（使用者 2026-10-13 由 5 輪改為 3 輪；2026-10-20 再改為 2 輪：
    # 6.2 中 tech_agent 的提案在第 3～5 輪幾乎沒變，多的輪數主要是刪掉或收斂提案）---
    M3_DEBATE_ROUNDS: int = int(os.getenv("M3_DEBATE_ROUNDS", "2"))

    # --- ⑥ 退回 ③（returns.py）：⑥ 檢查與修正後仍「沒有來源支持」的主線項目，退回 ③ 換新提案。
    # 每個「代碼 × 製程」最多退回幾次；新提案仍沒有來源支持就留著、不再退回，所以流程只做一輪：0＝不退回，1 以上＝退回一次 ---
    M3_MAX_RETURNS: int = int(os.getenv("M3_MAX_RETURNS", "1"))
    # 退回時另給的搜尋次數（新的額度，不沿用第一次剩下的；第一次可能已用完）；可用 .env 的 M3_RETURN_SEARCHES_<角色> 覆寫
    _RETURN_QUOTA_DEFAULTS = {"tech": 2, "consultant": 2, "waste": 0}
    M3_RETURN_SEARCH_QUOTAS: dict[str, int] = {
        role: int(os.getenv(f"M3_RETURN_SEARCHES_{role.upper()}", str(default)))
        for role, default in _RETURN_QUOTA_DEFAULTS.items()
    }


settings = Settings()
