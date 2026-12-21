# 產業共生機會辨識 Agent 系統

以 Agentic AI 協助辨識產業共生（工業廢棄物再利用）機會：業者在對話框描述想做的事，系統依情境依序訪談需求、提出可行的再利用技術、檢查法規風險，並確認每項結論都有可查證的來源，最後產生可下載 PDF 的總結報告。

- 前端：R Shiny（對話介面）
- 後端：Python／FastAPI＋LangGraph（固定流程）＋pydantic-ai（各 agent）
- 資料庫：PostgreSQL＋pgvector（流程存檔、網頁全文快取）
- LLM：全部經 OpenRouter 呼叫；網路搜尋用 Tavily

## 流程

```
使用者的第一句話
  → route agent 判斷情境
  → ① 需求訪談（逐項詢問廢棄物性質、產量等，業者確認）
  → ③ 再生技術可行性（多個角色辯論，網路搜尋找依據）        ← 情境 1、2
  → ④ 法規檢查（像人查法規書一樣查法規 wiki；不確定時逐題問業者，最多 2 輪）
  → ⑥ 來源確認（逐項比對來源原文；沒有依據的先修正、仍不行退回 ③ 重提一次）
  → 總結報告（程式組合，不經 LLM；可下載 PDF）
```

| 情境 | 使用者想做的事 | 經過的模組 |
|---|---|---|
| 1 | 不知道廢棄物怎麼處理 | ① ③ ④ ⑥ |
| 2 | 想找再利用技術 | ① ③ ④ ⑥ |
| 3 | 已有技術，想確認法規風險 | ① ④ ⑥ |

設計原則：流程走到哪一站由程式決定，不讓 LLM 決定；數字只來自程式計算；每項結論的來源由程式比對搜尋紀錄補上，不讓 LLM 自己寫出處。

## 使用者自帶金鑰

部署在網路上時，主機不放任何 API 金鑰，費用由使用者自己的帳號支付：

- **OpenRouter**：在側欄按「用 OpenRouter 登入」，到 OpenRouter 網站同意後回到本系統（OAuth PKCE），系統取得一把只屬於您、預設一天後失效的金鑰；您可以隨時在 OpenRouter 的 Keys 頁面收回
- **Tavily**：在側欄貼上您的 Tavily 金鑰（網路搜尋用）

兩把金鑰只存在這次連線的伺服器記憶體，每次呼叫後端時隨請求帶上；後端只在這次請求期間使用（`backend/core/user_keys.py`），不寫進流程存檔、執行紀錄或 log。

## 資料夾

```
frontend/app.R, www/oauth.js     R Shiny 前端；OpenRouter 登入
backend/main.py                  後端啟動
backend/orchestrator/            API（唯一窗口）、LangGraph 流程、route agent、總結報告
backend/modules/m1_requirement/  ① 需求訪談
backend/modules/m3_tech_feasibility/  ③ 再生技術可行性
backend/modules/m4_regulation/   ④ 法規檢查
backend/modules/m6_grounding/    ⑥ 來源確認
backend/core/                    共用：設定、LLM、使用者金鑰、PostgreSQL、代碼表、交接格式
backend/tools/web_search.py      Tavily 搜尋（只收政府、期刊、學術平台等網域）
data/代碼.xlsx                   廢棄物、行業別、製程別代碼表
data/再利用案例.xlsx             ③ 參考的再利用案例
db_setup/                        建立 PostgreSQL 資料表
eval/tests/                      單元測試（不呼叫 LLM、不連網）
deploy/                          Docker Compose 部署
```

## 法規 wiki（不在本 repo，需自備）

④ 查閱的法規 wiki 沒有放在 repo 裡。請自行準備一個資料夾（本機預設 `data/law_wiki/`，或用環境變數 `LAW_WIKI_DIR` 指定），格式如下：

```
law_wiki/
  index.md          目錄：agent 第一個讀的頁面，列出各頁的頁名與一行摘要
  overview.md       （選用）判斷路徑總覽
  laws/<法規>.md    各法規的摘要頁（只用來找路，不能被引用）
  concepts/、procedures/、authorities/ …  其他摘要頁（子資料夾名稱不限）
  raw/<法規>_原文.md  法規原文：唯一可被引用的內容
```

- 頁面之間用 `[[頁名]]` 或 `[[頁名#錨點|顯示文字]]` 連結
- `raw/` 原文用 Markdown 標題切段落：任何層級的 `第N條`、以及其他第 2 層標題（例如附表的 `## 編號十、…`）是可引用的段落；章、節標題不算
- 引用格式＝`<法規>_原文#<段落標題>`，例如 `廢棄物清理法_原文#第39條`；⑥ 會核對引用的段落確實存在
- 檔名為 `CLAUDE`、`log`、`_tags` 的頁面與 `_build/` 資料夾會被略過（給維護者用）

## 本機執行

需求：Python 3.12、R 4.5、PostgreSQL 18＋pgvector。

```bash
pip install -r requirements.txt
# 根目錄 .env（不進版本控制）：DATABASE_URL=postgresql://帳號:密碼@localhost:5432/industrial_symbiosis
# 本機開發可另放 OPENROUTER_API_KEY、TAVILY_API_KEY，前端設 REQUIRE_USER_KEYS=false 即不必登入
python db_setup/init_db.py

cd backend && python -m uvicorn main:app --loop core.pg_client:new_event_loop
cd frontend && Rscript -e "shiny::runApp('app.R')"
```

R 套件：shiny、bslib、jsonlite、httr2、shinychat、commonmark（版本見 `frontend/Dockerfile`）。

單元測試（免費，不呼叫 LLM）：

```bash
cd eval && python -m unittest discover -s tests
```

## 部署到雲端主機（Docker）

1. 準備一台 Linux 主機（安裝 Docker 與 Docker Compose）與一個網域，DNS 指到這台主機；開放 80、443 埠
2. 把法規 wiki 資料夾傳到主機（例如 `/srv/law_wiki`）
3. 在專案根目錄：

```bash
cp deploy/.env.example deploy/.env    # 填網域、資料庫密碼、法規 wiki 路徑（不填任何 API 金鑰）
docker compose -f deploy/docker-compose.yml --env-file deploy/.env up -d --build
```

Caddy 會自動申請 HTTPS 憑證（OpenRouter 登入的回呼網址必須是 https）。對外只開 Caddy；後端與資料庫只在內部網路。網址不公開時，只有拿到網址的人能使用，頁面也請搜尋引擎不要收錄。

執行紀錄（`result.json`、`trace.json`）存在 Docker volume `runs`，含業者輸入的資料，請勿對外開放；流程存檔可用 `db_setup/cleanup_checkpoints.py` 清理。
