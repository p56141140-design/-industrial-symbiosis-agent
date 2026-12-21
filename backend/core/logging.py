"""共用的 log 設定（骨架）。

後端啟動時（main.py）呼叫一次 setup_logging()；各模組照常用標準庫 `logging.getLogger(__name__)` 寫 log。
之後要加上寫檔（例如 outputs/runs/ 的 run_log）或依工單 run_id 分開記錄時，集中在這裡改。

注意：檔名和標準庫 logging 相同，但它在 core 套件底下，只能以 `core.logging` 匯入，不會遮蔽標準庫。
"""
import logging

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format=LOG_FORMAT)
