"""清理工單存檔（LangGraph checkpointer，PostgreSQL langgraph schema）。

保留期限（core/config.py，可在 .env 覆寫）：
- 已完成（status = completed）：最後更新超過 CHECKPOINT_COMPLETED_RETENTION_DAYS（30）天後刪除
  （結果已寫入 outputs/runs/）
- 其他（暫停中、等待使用者回覆、或中途停止）：超過 CHECKPOINT_PAUSED_RETENTION_DAYS（7）天後刪除
只刪 langgraph schema 的工單，不會動到其他資料。

執行頻率尚未決定（手動或排程），目前手動執行（在專案根目錄）：
    python db_setup/cleanup_checkpoints.py            # 實際刪除
    python db_setup/cleanup_checkpoints.py --dry-run  # 只列出會刪哪些，不刪
"""
import argparse
import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from core import pg_client  # noqa: E402
from core.config import settings  # noqa: E402
from orchestrator.graph import postgres_checkpointer  # noqa: E402


def _expired(status: str | None, updated_at: datetime, now: datetime) -> bool:
    days = (settings.CHECKPOINT_COMPLETED_RETENTION_DAYS if status == "completed"
            else settings.CHECKPOINT_PAUSED_RETENTION_DAYS)
    return now - updated_at > timedelta(days=days)


async def cleanup(dry_run: bool) -> None:
    await pg_client.open_pool()
    try:
        saver = postgres_checkpointer()
        async with pg_client.get_pool().connection() as conn:
            threads = [r[0] for r in await (await conn.execute(
                "SELECT DISTINCT thread_id FROM langgraph.checkpoints ORDER BY 1"
            )).fetchall()]
        now = datetime.now(timezone.utc)
        deleted = kept = 0
        for thread_id in threads:
            latest = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
            if latest is None:
                continue
            status = latest.checkpoint["channel_values"].get("status")
            updated_at = datetime.fromisoformat(latest.checkpoint["ts"])
            if _expired(status, updated_at, now):
                print(f"{'[dry-run] 會刪除' if dry_run else '刪除'} {thread_id}（{status}，最後更新 {updated_at:%Y-%m-%d}）")
                if not dry_run:
                    await saver.adelete_thread(thread_id)
                deleted += 1
            else:
                kept += 1
        print(f"共 {len(threads)} 張工單：{'會' if dry_run else '已'}刪除 {deleted}、保留 {kept}")
    finally:
        await pg_client.close_pool()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="只列出會刪哪些工單，不實際刪除")
    args = parser.parse_args()
    asyncio.run(cleanup(args.dry_run), loop_factory=pg_client.selector_loop_factory())


if __name__ == "__main__":
    main()
