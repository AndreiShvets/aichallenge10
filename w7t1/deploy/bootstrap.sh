#!/bin/sh
# Сервис с нуля одной командой — на свежем сервере с Debian или Ubuntu.
#
#   sh bootstrap.sh
#
# Ставит Docker, если его нет (нужен sudo — спросит пароль один раз), создаёт файл .env
# с ключом GigaChat (ввод не отображается) и запускает выкладку. Существующее не трогает:
# повторный запуск просто обновляет стек.
set -eu

cd "$(dirname "$0")"

if ! command -v docker > /dev/null 2>&1; then
    echo "==> Ставлю Docker официальным установщиком"
    curl -fsSL https://get.docker.com -o /tmp/get-docker.sh
    sudo sh /tmp/get-docker.sh
    sudo usermod -aG docker "$USER"
    echo "==> Docker установлен. Выйдите с сервера, зайдите снова и повторите запуск — группа docker должна примениться."
    exit 0
fi

if ! docker info > /dev/null 2>&1; then
    echo "==> Docker есть, но текущему пользователю он недоступен. Выйдите и зайдите снова (группа docker) либо выполните: sudo usermod -aG docker $USER" >&2
    exit 1
fi

if [ ! -f .env ]; then
    echo "==> Файл .env отсутствует — создаю"
    read -r -s -p "Ключ GigaChat (GIGACHAT_CREDENTIALS), ввод не отображается: " key < /dev/tty
    echo > /dev/tty
    if [ -z "$key" ]; then
        echo "Ключ не введён — прервано." >&2
        exit 1
    fi
    # Права 0600 с момента создания: ключ не должен успеть стать читаемым для всех.
    (umask 077; printf 'GIGACHAT_CREDENTIALS=%s\nGIGACHAT_SCOPE=GIGACHAT_API_PERS\nEMBED_MODEL=nomic-embed-text\nLOCAL_MODEL=qwen2.5:7b\n' "$key" > .env)
    echo "==> .env создан (права 0600)"
fi

exec sh ./deploy.sh
