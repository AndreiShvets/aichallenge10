# Контекст сборки — корень репозитория: образ берёт индекс курса из w7t1/index.
#   docker build -f w7t1/backend/Dockerfile -t course-assistant-backend .
FROM python:3.12-slim

# Кэш токена GigaChat и всё временное — в /tmp: код лежит у пользователя без прав на запись.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    INDEX_DIR=/app/data \
    OPENAPI_FILE=/app/contract/openapi.yaml \
    MAP_FILE=/app/data/course_map.json \
    OLLAMA_URL=http://ollama:11434 \
    HOST=0.0.0.0 \
    PORT=8080
# Заметки устройств — в постоянном томе: корень образа доступен только для чтения.
ENV NOTES_FILE=/data/notes.json

WORKDIR /app
COPY w7t1/backend/*.py ./
COPY w7t1/backend/certs certs
COPY w7t1/openapi/openapi.yaml contract/openapi.yaml
COPY w7t1/index/index_structure.json data/index_structure.json
# Карта курса (w7t5): собирается заранее w7t5/build_map.py и меняется только вместе с README заданий.
COPY w7t5/course_map.json data/course_map.json
# Ставки тарифа — для стоимости обращений к моделям в метриках (тот же файл, что в корне репозитория).
COPY ai_models_prices.json data/prices.json

RUN useradd --system --uid 10001 --no-create-home app \
    # /data — точка монтирования тома заметок: новый именованный том наследует владельца каталога из образа,
    # иначе он остаётся у root и контейнер без прав не может записать заметки.
    && mkdir -p /tmp/w7t1 /data && chown app:app /tmp/w7t1 /data
USER app

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=4).status == 200 else 1)"]

CMD ["python", "app.py"]
