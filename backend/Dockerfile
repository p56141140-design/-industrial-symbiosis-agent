# 後端（FastAPI）。在專案根目錄建置：docker compose -f deploy/docker-compose.yml build
FROM python:3.12.8-slim-bookworm

# 總結報告 PDF 的中文字型（Noto Sans CJK；.ttc 的第 3 個是繁體中文，見 core/config.py 的 REPORT_FONT_INDEX）
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend backend
COPY db_setup db_setup
COPY ["data/代碼.xlsx", "data/再利用案例.xlsx", "data/"]

ENV PYTHONUNBUFFERED=1 \
    REPORT_FONT_PATH=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc \
    REPORT_FONT_INDEX=3 \
    LAW_WIKI_DIR=/law_wiki

WORKDIR /app/backend
# 每次啟動先建立／更新資料表（可重複執行），再啟動 API；只在 compose 的內部網路開 8000，不對外
CMD ["sh", "-c", "python ../db_setup/init_db.py && exec python -m uvicorn main:app --host 0.0.0.0 --port 8000 --loop core.pg_client:new_event_loop"]
