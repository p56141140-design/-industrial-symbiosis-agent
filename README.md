# 產業共生機會辨識 Agent 系統

以 Agentic AI 協助辨識產業共生（工業廢棄物再利用）機會：業者在對話框描述想做的事，系統依情境依序訪談需求、提出可行的再利用技術、檢查法規風險，並確認每項結論都有可查證的來源，最後產生可下載 PDF 的總結報告。

- 前端：Gradio（Colab 版的網頁介面）；另有 R Shiny 版（本機用）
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

## 在 Google Colab 執行（建議）

[用 Colab 打開筆記本](https://colab.research.google.com/github/p56141140-design/-industrial-symbiosis-agent/blob/main/colab/run_in_colab.ipynb)（`colab/run_in_colab.ipynb`），由上到下依序執行即可：筆記本會下載程式碼（含法規 wiki）、安裝 PostgreSQL＋pgvector 與中文字型、啟動後端，最後在筆記本裡顯示網頁介面。第一次執行時 Colab 會提醒筆記本不是 Google 提供的，選「仍要執行」。

需要準備 **OpenRouter 金鑰**與 **Tavily 金鑰**：費用由您自己的帳號支付。建議存在 Colab 的「密鑰」（左側欄 🔑，名稱 `OPENROUTER_API_KEY`、`TAVILY_API_KEY`，打開筆記本存取權），只存在您的 Google 帳號、不會隨筆記本分享；沒有設定時筆記本會請您以隱藏輸入貼上，不會顯示也不會存檔。

網頁介面預設不產生公開網址（拿到網址的人都能使用、花的是您的金鑰），需要時把筆記本最後一格的 `SHARE` 改成 `True`。

## 資料夾

```
frontend/gradio_app.py           Gradio 前端（Colab 版）；gradio_render.py 是每站成果的顯示格式
frontend/app.R, www/oauth.js     R Shiny 前端（本機用；功能與 Gradio 版相同）與 OpenRouter 登入
colab/run_in_colab.ipynb         Colab 筆記本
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
```

## 法規 wiki（`data/law_wiki/`）

④ 查閱的法規 wiki 放在 `data/law_wiki/`（可用環境變數 `LAW_WIKI_DIR` 改成其他資料夾；維護規則見其中的 `CLAUDE.md`）。格式如下：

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

## 本機執行（不用 Colab 時）

需求：Python 3.12、R 4.5、PostgreSQL 18＋pgvector。

```bash
pip install -r requirements.txt
# 根目錄 .env（不進版本控制）：DATABASE_URL=postgresql://帳號:密碼@localhost:5432/industrial_symbiosis
# 同一個 .env 放 OPENROUTER_API_KEY、TAVILY_API_KEY
python db_setup/init_db.py

cd backend && python -m uvicorn main:app --loop core.pg_client:new_event_loop
cd frontend && python gradio_app.py                      # Gradio 介面（http://localhost:7860）
# 或 R Shiny 介面：REQUIRE_USER_KEYS=false Rscript -e "shiny::runApp('app.R')"
```

R Shiny 版需要的 R 套件：shiny 1.14.0、bslib 0.11.0、jsonlite 2.0.0、httr2 1.3.0、shinychat 0.4.0、commonmark 2.0.0。
Shiny 版也支援使用者用 OpenRouter 帳號登入、自帶金鑰（後端設 `REQUIRE_USER_KEYS=true` 時每次請求都要帶金鑰，見 `backend/core/user_keys.py`），供日後架在網路上使用。

單元測試（免費，不呼叫 LLM）：

```bash
cd eval && python -m unittest discover -s tests
```
