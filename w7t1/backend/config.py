"""Настройки сервиса из окружения; локально недостающее берётся из .env выше по дереву.

В контейнере переменные задаёт compose из файла с секретами на сервере. Локально, при разработке,
ключ лежит в .env над репозиторием — тот же файл, что используют задачи курса. Содержимое .env
нигде не печатается.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
SERVICE_DIR = BACKEND_DIR.parent
REPO_ROOT = SERVICE_DIR.parent
VERSION = "0.2.0"
LOCAL_MODEL = "qwen2.5:7b"
CLOUD_MODEL = "GigaChat"
EMBED_MODEL = "nomic-embed-text"


class ServiceError(RuntimeError):
    """Ошибка запуска или настройки сервиса — единственный тип ошибки сценария."""


def find_env_file(start: Path) -> Path | None:
    for directory in (start, *start.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    return None


def load_env_file(path: Path) -> None:
    """Читает .env в os.environ, не перетирая уже заданные переменные."""
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        os.environ.setdefault(key, value.strip().strip("'\""))


@dataclass(frozen=True)
class Settings:
    """Всё, что сервис узнаёт из окружения при старте."""

    host: str
    port: int
    ollama_url: str
    local_model: str
    cloud_model: str
    embed_model: str
    gigachat_credentials: str
    gigachat_scope: str
    index_dir: Path
    openapi_file: Path
    num_ctx: int
    budget: int | None  # None — целиком, сколько влезет в окно
    max_tokens: int
    retries: int
    stub: bool  # модели заменены заглушками: тесты и CI без Ollama и GigaChat
    # Заметки и агент: значения по умолчанию — тесты и локальный запуск не обязаны их задавать.
    notes_file: Path = SERVICE_DIR / "data" / "notes.json"
    agent_steps: int = 6
    agent_model: str = ""  # пусто — агент на той же облачной модели, что и /api/ask


def load_settings() -> Settings:
    """Собирает настройки; переменные окружения важнее .env."""
    if not os.environ.get("GIGACHAT_CREDENTIALS"):
        env = find_env_file(BACKEND_DIR)
        if env is not None:
            load_env_file(env)

    def integer(name: str, default: int) -> int:
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        if not raw.isascii() or not raw.isdecimal() or int(raw) < 1:
            raise ServiceError(f"{name} должен быть положительным целым числом, получено «{raw}».")
        return int(raw)

    # 800 токенов ≈ 2160 символов — около трёх фрагментов целиком вместо двух с половиной при 500
    # (конфигурация w6t4): таблицы в третьем-четвёртом фрагменте оставались за границей.
    budget = os.environ.get("BUDGET", "800").strip()
    if budget != "full" and not budget.isdecimal():
        raise ServiceError(f"BUDGET: full или число токенов, получено «{budget}».")
    return Settings(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=integer("PORT", 8080),
        ollama_url=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
        local_model=os.environ.get("LOCAL_MODEL", LOCAL_MODEL),
        cloud_model=os.environ.get("CLOUD_MODEL", CLOUD_MODEL),
        embed_model=os.environ.get("EMBED_MODEL", EMBED_MODEL),
        gigachat_credentials=os.environ.get("GIGACHAT_CREDENTIALS", "").strip(),
        gigachat_scope=os.environ.get("GIGACHAT_SCOPE", "").strip() or "GIGACHAT_API_PERS",
        index_dir=Path(os.environ.get("INDEX_DIR") or SERVICE_DIR / "index"),
        openapi_file=Path(os.environ.get("OPENAPI_FILE") or SERVICE_DIR / "openapi" / "openapi.yaml"),
        num_ctx=integer("NUM_CTX", 4096),
        budget=None if budget == "full" else int(budget),
        max_tokens=integer("MAX_TOKENS", 700),
        retries=integer("RETRIES", 2),
        stub=os.environ.get("MODEL_PROVIDER", "real").strip().lower() == "stub",
        notes_file=Path(os.environ.get("NOTES_FILE") or SERVICE_DIR / "data" / "notes.json"),
        agent_steps=integer("AGENT_STEPS", 6),
        agent_model=os.environ.get("AGENT_MODEL", "").strip(),
    )
