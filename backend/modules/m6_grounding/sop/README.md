# 模組 6 資料來源確認：SOP

這個資料夾放本模組 agent 的操作手冊（SOP），一個 agent 一份。所有 agent 共用的守則在 `backend/core/sop_common.md`；agent 執行前先讀共用守則，再讀自己的手冊（由各模組程式的 `sop_prompt()` 組成系統提示詞）。設計見 `docs/建置紀錄/模組6建置.md`。

| 手冊 | agent | 工作 |
|---|---|---|
| `judge.md` | 判斷者（`judge.py`） | 判斷來源是否支持用途與理由；只判斷、不修改 |
| `repair.md` | 修正 agent（`repair.py`） | 三個版本共用；只改理由與證據，每題 3 次搜尋（關鍵說法先搜尋補來源，找不到才刪或改寫） |
