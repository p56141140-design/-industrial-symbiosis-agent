"""後端啟動（大樓的大門）：開啟連線、準備共用服務，登記與前端對接的窗口。

- 前端所有溝通只透過 orchestrator/api.py 這一個窗口（在檔案最後登記）；
  各模組（含模組 1）不設自己的 API；模組 1 的多輪訪談由 graph 的 ① 站以 interrupt 處理
  （modules/m1_requirement/node.py）。
- 啟動時：開 PostgreSQL 連線池、組好 graph（工單存在 PostgreSQL）。

啟動（在 backend/ 目錄；Windows 必須指定 SelectorEventLoop，見 core/pg_client.py）：
    python -m uvicorn main:app --loop core.pg_client:new_event_loop --host 0.0.0.0 --port 8000
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from core import pg_client
from core.logging import setup_logging
from orchestrator import api as orchestrator_api
from orchestrator.graph import build_graph, postgres_checkpointer

setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await pg_client.open_pool()
    app.state.graph = build_graph(postgres_checkpointer())
    yield
    await pg_client.close_pool()


app = FastAPI(title="Industrial Symbiosis Agent Backend", lifespan=lifespan)

# 登記 orchestrator/api.py（唯一與前端對接的窗口）
app.include_router(orchestrator_api.router)
