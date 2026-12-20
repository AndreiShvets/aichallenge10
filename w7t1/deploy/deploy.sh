#!/bin/sh
# Выкладка на сервере: скачать готовые образы, перезапустить стек и дождаться его здоровья.
# Ничего не собирает — образы приходят из CI. Работает без sudo: пользователь в группе docker.
#
#   BACKEND_IMAGE=… WEB_IMAGE=… sh deploy.sh
# Без переменных берутся образы с тегом latest.
set -eu

cd "$(dirname "$0")"

if [ ! -f .env ]; then
    echo "Нет файла .env рядом с compose.yaml. Создайте его по образцу .env.example." >&2
    exit 1
fi

BACKEND_IMAGE="${BACKEND_IMAGE:-ghcr.io/andreishvets/aichallenge10-w7t1-backend:latest}"
WEB_IMAGE="${WEB_IMAGE:-ghcr.io/andreishvets/aichallenge10-w7t1-web:latest}"
export BACKEND_IMAGE WEB_IMAGE

echo "==> Образы: $BACKEND_IMAGE, $WEB_IMAGE"
docker compose pull --quiet backend web ollama prometheus grafana

echo "==> Перезапуск стека"
docker compose up -d --remove-orphans

echo "==> Ожидание готовности (модели докачиваются при первом запуске)"
attempt=1
until curl -fsS --max-time 5 http://127.0.0.1/api/health > /tmp/w7t1-health.json 2> /dev/null; do
    if [ "$attempt" -ge 90 ]; then
        echo "Сервис не стал здоровым за отведённое время. Последние строки журнала:" >&2
        docker compose logs --tail 40 >&2
        exit 1
    fi
    attempt=$((attempt + 1))
    sleep 5
done

echo "==> Состояние"
cat /tmp/w7t1-health.json
echo
docker compose ps
docker image prune --force > /dev/null
