"""建立系統用的 PostgreSQL 資料庫、schema 與資料表。可重複執行（已存在的不會重建）。

步驟：
1. 若 DATABASE_URL 指定的資料庫還不存在，連到同一台伺服器的 postgres 管理資料庫建立它
2. 依編號順序執行 db_setup/init/*.sql（schema、模組 6 的全文快取）
3. 在 langgraph schema 建立工單存檔（LangGraph checkpointer）的資料表

每一步印出結果；出錯就停下並指出是哪一步、哪個檔案。
連線資訊只從根目錄 .env 的 DATABASE_URL 讀取，不印出密碼。

執行（在專案根目錄）：
    python db_setup/init_db.py
"""
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

import psycopg  # noqa: E402
from psycopg import sql  # noqa: E402
from psycopg.conninfo import conninfo_to_dict, make_conninfo  # noqa: E402

from core import pg_client  # noqa: E402
from core.config import settings  # noqa: E402

INIT_SQL_DIR = Path(__file__).resolve().parent / "init"


def _target() -> tuple[str, str]:
    """（資料庫名稱, 管理資料庫的連線字串）。"""
    if not settings.DATABASE_URL:
        sys.exit("DATABASE_URL 未設定：請在根目錄 .env 加入 DATABASE_URL=postgresql://帳號:密碼@主機:5432/資料庫名")
    params = conninfo_to_dict(settings.DATABASE_URL)
    dbname = params.get("dbname")
    if not dbname:
        sys.exit("DATABASE_URL 沒有指定資料庫名稱（網址最後的 /資料庫名）")
    return dbname, make_conninfo(settings.DATABASE_URL, dbname="postgres")


def ensure_database() -> None:
    dbname, admin_conninfo = _target()
    with psycopg.connect(admin_conninfo, autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (dbname,)).fetchone()
        if exists:
            print(f"[1] 資料庫 {dbname} 已存在")
            return
        conn.execute(sql.SQL("CREATE DATABASE {} ENCODING 'UTF8'").format(sql.Identifier(dbname)))
        print(f"[1] 已建立資料庫 {dbname}")


def run_init_sql() -> None:
    files = sorted(INIT_SQL_DIR.glob("*.sql"))
    with psycopg.connect(settings.DATABASE_URL, autocommit=True) as conn:
        for path in files:
            try:
                conn.execute(path.read_text(encoding="utf-8"))
            except Exception as exc:
                sys.exit(f"[2] 執行 {path.name} 失敗：{exc}")
            print(f"[2] 已執行 {path.name}")


async def setup_checkpointer() -> None:
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    await pg_client.open_pool()
    try:
        await AsyncPostgresSaver(pg_client.get_pool()).setup()
        async with pg_client.get_pool().connection() as conn:
            rows = await (await conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'langgraph' ORDER BY 1"
            )).fetchall()
    finally:
        await pg_client.close_pool()
    print(f"[3] 工單存檔資料表（langgraph schema）：{', '.join(r[0] for r in rows)}")


def main() -> None:
    ensure_database()
    run_init_sql()
    asyncio.run(setup_checkpointer(), loop_factory=pg_client.selector_loop_factory())
    print("完成")


if __name__ == "__main__":
    main()
