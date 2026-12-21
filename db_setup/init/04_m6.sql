-- 模組 6（來源確認）的資料：全文快取。可重複執行。
-- docs/建置紀錄/模組6建置.md G3：摘要找不到依據時用 Tavily Extract 抓全文，依網址快取；
-- 抓不到也存（content IS NULL），讓 A、C、E 對照同一份原文、看到一樣的結果
CREATE SCHEMA IF NOT EXISTS m6;

CREATE TABLE IF NOT EXISTS m6.fulltext_cache (
    url        text        PRIMARY KEY,
    content    text,
    fetched_at timestamptz NOT NULL DEFAULT now()
);
