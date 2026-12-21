"""單元測試套件。

保險：禁止任何測試真的呼叫 LLM（pydantic-ai 的 ALLOW_MODEL_REQUESTS）。忘了套用假模型
（tests/_fakes.py 的 fake_models()）時會直接報錯，而不是用 .env 的金鑰真的呼叫 API、花錢；
FunctionModel 等測試用的假模型不受影響。也禁止真的呼叫 Tavily 搜尋（見下方 TAVILY_API_KEY）。
"""
import os
import sys
from pathlib import Path

# 保險：測試期間沒有 Tavily 金鑰（core/config.py 的 load_dotenv 不會覆寫已存在的環境變數），
# 忘了換成假搜尋時 tavily_search() 直接報錯，不會真的連網、花錢
os.environ["TAVILY_API_KEY"] = ""
# 單元測試不真的等待重試（模組 3 的 run_role 與評分器重試前的等待秒數）
os.environ["M3_RETRY_WAIT_SEC"] = "0"
os.environ["M3_JUDGE_RETRY_WAIT_SEC"] = "0"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "backend"))

import pydantic_ai.models  # noqa: E402

pydantic_ai.models.ALLOW_MODEL_REQUESTS = False
