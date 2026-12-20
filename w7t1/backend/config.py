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
VERSION = "0.5.0"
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
    # Карта курса (w7t5): JSON, собранный w7t5/build_map.py; лежит в репозитории рядом с заданием.
    map_file: Path = REPO_ROOT / "w7t5" / "course_map.json"
    agent_steps: int = 6
    agent_model: str = ""  # пусто — агент на той же облачной модели, что и /api/ask
    # Наблюдатель (w7t3): агрегаты из Prometheus, ежедневная сводка и предупреждения по почте.
    prometheus_url: str = "http://127.0.0.1:9090"
    report_time: str = "20:00"  # локальное время сводки, ЧЧ:ММ
    report_tz_offset: int = 3  # часы относительно UTC: Москва
    alert_check_minutes: int = 5
    alert_error_ratio: float = 0.1  # доля 5xx за 10 минут, с которой поднимается предупреждение
    token_budget_hour: int = 0  # 0 — без лимита; иначе предупреждение при превышении за час
    balance_min_tokens: int = 0  # 0 — без порога; иначе предупреждение, когда остаток пакета ниже
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_security: str = "starttls"  # starttls | ssl | none
    smtp_user: str = ""
    smtp_password: str = ""
    mail_from: str = ""
    mail_to: str = ""
    scheduler: bool = True  # SCHEDULER=off — наблюдатель без расписания (тесты, локальный запуск)
    report_on_start: bool = False  # REPORT_ON_START=1 — сводка сразу после старта, для проверки доставки
    # Стоимость и нагрузка (w7t4). Выключатели нужны для честного сравнения «до/после» на одном коде.
    cache_enabled: bool = True  # CACHE=off — кэш ответов выключен
    cache_ttl: int = 86400
    cache_max: int = 500
    tools_by_intent: bool = True  # TOOLS_BY_INTENT=off — агенту всегда все схемы инструментов
    small_talk: bool = True
    narrative_model: str = "local"  # local | cloud — кто пишет комментарии к сводкам и предупреждениям
    rate_limit_per_hour: int = 30  # запросов на устройство в час; 0 — без лимита
    daily_token_budget: int = 300_000  # 0 — без бюджета
    ollama_parallel: int = 1
    gigachat_parallel: int = 4  # больше — GigaChat личного тарифа отвечает 429 (замер w7t4); меньше — очередь не успевает за 40-секундными ответами
    queue_wait_seconds: int = 60  # ответ облака занимает до 40 с: очередь должна вмещать ещё один ответ
    ollama_queue_wait: int = 3  # локальная модель одна и медленная: ждать её дольше — значит просто отложить ответ облака
    agent_step_timeout: int = 30
    turn_deadline: int = 50
    local_timeout: int = 150  # LOCAL_TIMEOUT — лимит одного обращения к локальной модели, секунды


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

    def whole(name: str, default: int) -> int:
        """Целое от 0: у порогов 0 означает «выключено»."""
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        if not raw.isascii() or not raw.isdecimal():
            raise ServiceError(f"{name} должен быть целым числом от 0, получено «{raw}».")
        return int(raw)

    def ratio(name: str, default: float) -> float:
        """Доля от 0 до 1."""
        raw = os.environ.get(name)
        if raw is None or raw == "":
            return default
        try:
            value = float(raw.replace(",", "."))
        except ValueError as exc:
            raise ServiceError(f"{name}: число от 0 до 1, получено «{raw}».") from exc
        if not 0 <= value <= 1:
            raise ServiceError(f"{name}: число от 0 до 1, получено «{raw}».")
        return value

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
        local_timeout=integer("LOCAL_TIMEOUT", 150),
        budget=None if budget == "full" else int(budget),
        max_tokens=integer("MAX_TOKENS", 700),
        retries=integer("RETRIES", 2),
        stub=os.environ.get("MODEL_PROVIDER", "real").strip().lower() == "stub",
        notes_file=Path(os.environ.get("NOTES_FILE") or SERVICE_DIR / "data" / "notes.json"),
        map_file=Path(os.environ.get("MAP_FILE") or REPO_ROOT / "w7t5" / "course_map.json"),
        agent_steps=integer("AGENT_STEPS", 6),
        agent_model=os.environ.get("AGENT_MODEL", "").strip(),
        prometheus_url=os.environ.get("PROMETHEUS_URL", "http://127.0.0.1:9090").strip(),
        report_time=os.environ.get("REPORT_TIME", "20:00").strip(),
        report_tz_offset=integer("REPORT_TZ_OFFSET", 3),
        alert_check_minutes=integer("ALERT_CHECK_MINUTES", 5),
        alert_error_ratio=ratio("ALERT_ERROR_RATIO", 0.1),
        token_budget_hour=whole("TOKEN_BUDGET_HOUR", 0),
        balance_min_tokens=whole("BALANCE_MIN_TOKENS", 0),
        smtp_host=os.environ.get("SMTP_HOST", "").strip(),
        smtp_port=integer("SMTP_PORT", 587),
        smtp_security=os.environ.get("SMTP_SECURITY", "starttls").strip().lower(),
        smtp_user=os.environ.get("SMTP_USER", "").strip(),
        smtp_password=os.environ.get("SMTP_PASSWORD", "").strip(),
        mail_from=os.environ.get("MAIL_FROM", "").strip(),
        mail_to=os.environ.get("MAIL_TO", "").strip(),
        scheduler=os.environ.get("SCHEDULER", "on").strip().lower() != "off",
        report_on_start=os.environ.get("REPORT_ON_START", "").strip().lower() in ("1", "true", "yes", "on"),
        cache_enabled=os.environ.get("CACHE", "on").strip().lower() != "off",
        cache_ttl=integer("CACHE_TTL", 86400),
        cache_max=integer("CACHE_MAX", 500),
        tools_by_intent=os.environ.get("TOOLS_BY_INTENT", "on").strip().lower() != "off",
        small_talk=os.environ.get("SMALL_TALK", "on").strip().lower() != "off",
        narrative_model=os.environ.get("NARRATIVE_MODEL", "local").strip().lower() or "local",
        rate_limit_per_hour=whole("RATE_LIMIT_PER_HOUR", 30),
        daily_token_budget=whole("DAILY_TOKEN_BUDGET", 300_000),
        ollama_parallel=integer("OLLAMA_PARALLEL", 1),
        gigachat_parallel=integer("GIGACHAT_PARALLEL", 4),
        queue_wait_seconds=integer("QUEUE_WAIT_SECONDS", 60),
        ollama_queue_wait=integer("OLLAMA_QUEUE_WAIT", 3),
        agent_step_timeout=integer("AGENT_STEP_TIMEOUT", 30),
        turn_deadline=integer("TURN_DEADLINE", 50),
    )
