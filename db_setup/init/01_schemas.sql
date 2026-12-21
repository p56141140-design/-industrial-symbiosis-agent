-- 系統資料庫的分區（schema）。可重複執行。
-- langgraph       工單存檔（LangGraph checkpointer；資料表由 init_db.py 呼叫 setup() 建立）
-- m6              模組 6 的全文快取（schema 與資料表都在 04_m6.sql 建立）
CREATE SCHEMA IF NOT EXISTS langgraph;
