# Веб = собранная статика + Caddy, который раздаёт её и проксирует /api бэкенду.
# Контекст сборки — корень репозитория; dist должен быть собран заранее (npm run build):
#   docker build -f w7t1/apps/web/Dockerfile -t course-assistant-web .
FROM caddy:2.10.2-alpine

COPY w7t1/deploy/Caddyfile /etc/caddy/Caddyfile
COPY w7t1/apps/web/dist /srv

EXPOSE 80
