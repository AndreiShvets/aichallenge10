"""Сервер-шлюз в облако: ключ облачного API живёт здесь, а не в клиентском приложении.

Клиент знает только адрес шлюза и разовый токен сессии. Шлюз:
  - принимает запросы на /v1/chat и сам обращается к GigaChat или Veai;
  - не пропускает приватные данные, даже если клиент ошибся (privacy.PrivateGuard);
  - пишет журнал: что, куда и какого объёма ушло. По нему считается, сколько данных покинуло устройство.

Запуск:
  python3 gateway.py                                        # 127.0.0.1:8765
  python3 gateway.py --listen unix:/tmp/w6t5_gateway.sock   # сокет в файловой системе
  unshare -Urn python3 gateway.py --listen unix:/tmp/w6t5_gateway.sock   # без сети: честный офлайн

Unix-сокет существует, чтобы шлюз можно было запустить в изолированном сетевом пространстве
(unshare -Urn): у процесса нет ни адресов, ни DNS, но сокет в файловой системе виден снаружи.
Клиент подключается к нему, а облако для шлюза недостижимо по-настоящему.

Эндпоинты:
  GET  /health   — работает ли шлюз, есть ли сеть до провайдеров, какие ключи настроены
  GET  /stats    — сводка по журналу: вызовы, токены, символы, блокировки
  POST /v1/chat  — {provider, prompt, max_tokens, json_schema, json_mode, tag, request_id}
"""

from __future__ import annotations

import copy
import json
import os
import secrets
import socket
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from gigachat_client import DEFAULT_SCOPE, GigaChatClient, GigaChatError, TOKEN_CACHE_FILE, default_ca_cert_files
import private_index
from ollama_client import OllamaClient, OllamaError
from privacy import PrivateGuard
from retrieval import RetrievalError, load_chunks
from veai_client import VeaiClient, VeaiError

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_LISTEN = "127.0.0.1:8765"
DEFAULT_TOKEN_FILE = PROJECT_DIR / ".gateway" / "session.token"
DEFAULT_LOG_FILE = PROJECT_DIR / "logs" / "gateway.jsonl"
PUBLIC_INDEX_STRATEGY = "structure"
CLOUD_PROVIDERS = ("gigachat", "veai")
DEFAULT_MODELS = {"gigachat": "GigaChat", "veai": "OpenAI/gpt-6.1-terra"}
# Куда стучаться, чтобы узнать, есть ли сеть. Сам запрос в облако стоит токенов, а connect — нет.
# API GigaChat — на 443; 9443 слушает только сервер авторизации (ngw.devices.sberbank.ru).
UPSTREAM_ADDRESS = {"gigachat": ("gigachat.devices.sberbank.ru", 443), "veai": ("api.veai.ru", 443)}
REACHABILITY_TIMEOUT = 2.0

OPTION_HELP = (
    ("--listen ADDR", "host:port (по умолчанию 127.0.0.1:8765) или unix:/путь/к/сокету"),
    ("--env PATH", "файл с ключами GIGACHAT_CREDENTIALS и VEAI_CREDENTIALS вместо поиска .env вверх по дереву"),
    ("--token-file PATH", "куда записать токен сессии для клиента (по умолчанию .gateway/session.token)"),
    ("--log PATH", "журнал отправок (по умолчанию logs/gateway.jsonl)"),
    ("--gigachat-model NAME", f"модель GigaChat (по умолчанию {DEFAULT_MODELS['gigachat']})"),
    ("--veai-model NAME", f"модель Veai (по умолчанию {DEFAULT_MODELS['veai']})"),
)


class AppError(RuntimeError):
    """Ошибка запуска шлюза: неверные аргументы, нет ключей, нет индекса."""


def find_env_file(start: Path) -> Path | None:
    for directory in (start, *start.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    return None


def load_env_file(path: Path) -> None:
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        os.environ.setdefault(key, value.strip().strip("'\""))


def closed_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Схема в строгом режиме OpenAI: в каждом объекте additionalProperties=false.

    Без этого модели OpenAI через шлюз Veai отклоняют запрос с HTTP 400 «Invalid request».
    """
    result = copy.deepcopy(schema)

    def close(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node.setdefault("additionalProperties", False)
            for value in node.values():
                close(value)
        elif isinstance(node, list):
            for value in node:
                close(value)

    close(result)
    return result


def reachable(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=REACHABILITY_TIMEOUT):
            return True
    except OSError:
        return False


class Cloud:
    """Провайдеры облака. Ключи читаются здесь — клиентское приложение их не видит."""

    def __init__(self, env_path: Path | None, gigachat_model: str, veai_model: str) -> None:
        self.models = {"gigachat": gigachat_model, "veai": veai_model}
        self.gigachat: GigaChatClient | None = None
        self.veai: VeaiClient | None = None
        path = env_path or find_env_file(PROJECT_DIR)
        if path is None:
            print("Предупреждение: .env с ключами облака не найден — шлюз работает, облако недоступно.",
                  file=sys.stderr)
            return
        load_env_file(path)
        credentials = os.environ.get("GIGACHAT_CREDENTIALS", "").strip()
        if credentials:
            self.gigachat = GigaChatClient(
                credentials=credentials,
                scope=os.environ.get("GIGACHAT_SCOPE", "").strip() or DEFAULT_SCOPE,
                ca_cert_files=default_ca_cert_files(), token_cache_file=TOKEN_CACHE_FILE, http_logger=None)
        veai_key = os.environ.get("VEAI_CREDENTIALS", "").strip()
        if veai_key:
            self.veai = VeaiClient(api_key=veai_key)

    def providers(self) -> list[str]:
        return [name for name in CLOUD_PROVIDERS
                if (name == "gigachat" and self.gigachat is not None) or (name == "veai" and self.veai is not None)]

    def online(self) -> dict[str, bool]:
        return {name: reachable(*UPSTREAM_ADDRESS[name]) for name in self.providers()}

    def chat(self, provider: str, prompt: str, max_tokens: int, json_schema: dict[str, Any] | None,
             json_mode: bool) -> dict[str, Any]:
        """Один запрос в облако. Отдаёт текст, счётчики токенов и время."""
        started = time.monotonic()
        if provider == "gigachat":
            assert self.gigachat is not None
            body: dict[str, Any] = {
                "model": self.models["gigachat"],
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": max_tokens,
            }
            # Строгую схему GigaChat отклоняет (HTTP 400), поэтому только режим JSON.
            if json_schema is not None or json_mode:
                body["response_format"] = {"type": "json_object"}
            data = self.gigachat.chat_messages(None, body)
            choice = (data.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content")
            usage = data.get("usage") or {}
            # GigaChat считает во входе только обработанное заново, кэш префикса отдаёт отдельно.
            cached = int(usage.get("precached_prompt_tokens") or 0)
            fresh = int(usage.get("prompt_tokens") or 0)
            return {"text": text, "prompt_tokens": fresh + cached, "cached_prompt_tokens": cached,
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "seconds": round(time.monotonic() - started, 3), "model": self.models["gigachat"]}
        assert self.veai is not None
        # Шлюз Veai отклоняет json_object без схемы: свободный текст уходит без указания формата.
        data = self.veai.chat(self.models["veai"], prompt, max_tokens=max_tokens, temperature=0,
                              json_schema=closed_schema(json_schema) if json_schema is not None else None)
        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content")
        usage = data.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        return {"text": text,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "cached_prompt_tokens": int(details.get("cached_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "seconds": round(time.monotonic() - started, 3),
                # Отчёт узнаёт Veai по этой подписи и считает минуты: имя модели из каталога не годится.
                "model": "Veai terra"}


class UsageLog:
    """Журнал шлюза: по нему считается, что и какого объёма покинуло устройство."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, event: str, **fields: Any) -> None:
        record = {"ts": datetime.now().isoformat(timespec="seconds"), "event": event, **fields}
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def summary(self) -> dict[str, Any]:
        """Сводка по журналу: вызовы и токены по провайдерам, символы, блокировки."""
        totals: dict[str, Any] = {"forwarded": 0, "blocked": 0, "errors": 0, "chars_sent": 0,
                                  "chars_received": 0, "providers": {}, "blocked_reasons": []}
        # До первой отправки файла ещё нет: пустая сводка, а не отказ шлюза.
        if not self.path.is_file():
            return totals
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("event") == "forwarded":
                totals["forwarded"] += 1
                totals["chars_sent"] += int(record.get("chars_sent") or 0)
                totals["chars_received"] += int(record.get("chars_received") or 0)
                cell = totals["providers"].setdefault(record.get("provider"), {"calls": 0, "prompt_tokens": 0,
                                                                              "completion_tokens": 0, "seconds": 0.0})
                cell["calls"] += 1
                cell["prompt_tokens"] += int(record.get("prompt_tokens") or 0)
                cell["completion_tokens"] += int(record.get("completion_tokens") or 0)
                cell["seconds"] = round(cell["seconds"] + float(record.get("seconds") or 0), 3)
            elif record.get("event") == "blocked":
                totals["blocked"] += 1
                totals["blocked_reasons"].append(record.get("reasons") or [])
            elif record.get("event") == "error":
                totals["errors"] += 1
        return totals


def make_handler(cloud: Cloud, guard: PrivateGuard, token: str, log: UsageLog) -> type[BaseHTTPRequestHandler]:
    class GatewayHandler(BaseHTTPRequestHandler):
        server_version = "w6t5-gateway/1.0"

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            # В журнал и в ответ текст запроса не попадает: только объёмы и причины.
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 — имя метода задаёт http.server
            if self.path == "/health":
                self._send(200, {"ok": True, "providers": cloud.providers(), "online": cloud.online(),
                                 "models": {name: cloud.models[name] for name in cloud.providers()},
                                 "guard": {"private_terms": len(guard.private_terms)}})
            elif self.path == "/stats":
                if not self._authorized():
                    self._send(401, {"error": "нужен токен сессии"})
                    return
                self._send(200, log.summary())
            else:
                self._send(404, {"error": "нет такого пути"})

        def do_POST(self) -> None:  # noqa: N802 — имя метода задаёт http.server
            if self.path != "/v1/chat":
                self._send(404, {"error": "нет такого пути"})
                return
            if not self._authorized():
                self._send(401, {"error": "неверный токен сессии"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            except (ValueError, UnicodeDecodeError):
                self._send(400, {"error": "тело запроса — не JSON"})
                return
            provider = str(body.get("provider") or "")
            prompt = body.get("prompt")
            schema = body.get("json_schema")
            if provider not in CLOUD_PROVIDERS or not isinstance(prompt, str) or not prompt:
                self._send(400, {"error": "нужны provider (gigachat или veai) и непустой prompt"})
                return
            if schema is not None and not isinstance(schema, dict):
                self._send(400, {"error": "json_schema должен быть объектом"})
                return
            tag, request_id = str(body.get("tag") or ""), str(body.get("request_id") or "")
            reasons = guard.leak_reasons(prompt)
            if reasons:
                log.write("blocked", provider=provider, reasons=reasons, chars_sent=len(prompt), tag=tag,
                          request_id=request_id)
                self._send(403, {"error": "шлюз не отправляет приватные данные в облако", "reasons": reasons})
                return
            try:
                result = cloud.chat(provider, prompt, int(body.get("max_tokens") or 700), schema,
                                    bool(body.get("json_mode")))
            except (GigaChatError, VeaiError) as exc:
                log.write("error", provider=provider, error=str(exc)[:300], chars_sent=len(prompt), tag=tag,
                          request_id=request_id)
                self._send(502, {"error": f"облако недоступно: {exc}"})
                return
            if not isinstance(result.get("text"), str):
                log.write("error", provider=provider, error="в ответе нет текста", chars_sent=len(prompt), tag=tag,
                          request_id=request_id)
                self._send(502, {"error": "облако вернуло ответ без текста"})
                return
            log.write("forwarded", provider=provider, model=result["model"], chars_sent=len(prompt),
                      chars_received=len(result["text"]), prompt_tokens=result["prompt_tokens"],
                      cached_prompt_tokens=result["cached_prompt_tokens"],
                      completion_tokens=result["completion_tokens"], seconds=result["seconds"], tag=tag,
                      request_id=request_id)
            self._send(200, {**result, "provider": provider})

        def _authorized(self) -> bool:
            return self.headers.get("Authorization") == f"Bearer {token}"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 — сигнатуру задаёт http.server
            # Адрес клиента не печатается: у unix-сокета его нет.
            print(f"{self.command} {self.path} — {args[1] if len(args) > 1 else ''}", file=sys.stderr, flush=True)

    return GatewayHandler


class UnixHTTPServer(ThreadingHTTPServer):
    """HTTP через сокет в файловой системе: виден из другого сетевого пространства."""

    address_family = socket.AF_UNIX
    daemon_threads = True

    def __init__(self, path: str, handler: type[BaseHTTPRequestHandler]) -> None:
        self.unix_path = path
        super().__init__(path, handler)  # type: ignore[arg-type]

    def server_bind(self) -> None:
        if os.path.exists(self.unix_path):
            os.unlink(self.unix_path)  # сокет, оставшийся после падения прошлого шлюза
        self.socket.bind(self.unix_path)
        os.chmod(self.unix_path, 0o600)  # подключиться может только владелец
        self.server_name = "localhost"
        self.server_port = 0

    def server_activate(self) -> None:
        self.socket.listen(self.request_queue_size)


def parse_args(argv: list[str]) -> dict[str, Any]:
    options: dict[str, Any] = {"listen": DEFAULT_LISTEN, "env": None, "token_file": DEFAULT_TOKEN_FILE,
                               "log": DEFAULT_LOG_FILE, "gigachat_model": DEFAULT_MODELS["gigachat"],
                               "veai_model": DEFAULT_MODELS["veai"]}
    index = 0
    while index < len(argv):
        arg = argv[index]
        if "=" in arg:
            name, value = arg.split("=", 1)
        elif index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            name, value = arg, argv[index + 1]
            index += 1
        else:
            raise AppError(f"Не хватает значения для {arg}. Доступные: " + ", ".join(item[0] for item in OPTION_HELP))
        index += 1
        key = {"--listen": "listen", "--env": "env", "--token-file": "token_file", "--log": "log",
               "--gigachat-model": "gigachat_model", "--veai-model": "veai_model"}.get(name)
        if key is None:
            raise AppError(f"Неизвестный аргумент: {name}. Доступные: " + ", ".join(item[0] for item in OPTION_HELP))
        options[key] = Path(value).expanduser() if key in ("env", "token_file", "log") else value
    return options


def write_token(path: Path) -> str:
    """Разовый токен сессии: клиент показывает его шлюзу вместо ключа облака."""
    token = secrets.token_urlsafe(32)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(token)
    os.chmod(path, 0o600)  # файл мог остаться от прошлого запуска с другими правами
    return token


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        options = parse_args(list(sys.argv[1:] if argv is None else argv))
        try:
            # Приватный индекс строится здесь же, если его ещё нет: шлюз можно запустить первым.
            # В изолированной сети Ollama недоступна, но актуальный индекс строить не нужно — он читается.
            private_chunks = private_index.ensure(OllamaClient())
            public_chunks = load_chunks(PUBLIC_INDEX_STRATEGY)
        except (RetrievalError, OllamaError, OSError) as exc:
            raise AppError(f"{exc} Приватный индекс строится локальной Ollama при первом запуске.") from exc
        cloud = Cloud(options["env"], options["gigachat_model"], options["veai_model"])
        guard = PrivateGuard(private_chunks, public_chunks)
        token = write_token(Path(options["token_file"]))
        log = UsageLog(Path(options["log"]))
        listen = str(options["listen"])
        handler = make_handler(cloud, guard, token, log)
        server: ThreadingHTTPServer
        if listen.startswith("unix:"):
            server = UnixHTTPServer(listen[len("unix:"):], handler)
            where = f"unix:{listen[len('unix:'):]}"
        else:
            host, _, port = listen.rpartition(":")
            server = ThreadingHTTPServer((host or "127.0.0.1", int(port)), handler)
            where = f"http://{host or '127.0.0.1'}:{port}"
        server.daemon_threads = True
        print(f"Шлюз w6t5 слушает {where}.", flush=True)
        print(f"Ключи облака: {', '.join(cloud.providers()) or 'нет'}. Сеть до провайдеров: "
              f"{cloud.online() or '—'}.", flush=True)
        print(f"Защита от утечки: {len(guard.private_terms)} слов, встречающихся только в приватных заметках.",
              flush=True)
        print(f"Токен сессии: {options['token_file']} (права 0600). Журнал: {options['log']}.", flush=True)
        print("Ключи облака читает только этот процесс. Ctrl+C — остановка.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nШлюз остановлен.", flush=True)
        finally:
            server.server_close()
            if listen.startswith("unix:") and os.path.exists(listen[len("unix:"):]):
                os.unlink(listen[len("unix:"):])
        return 0
    except AppError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Ошибка: не удалось открыть сокет {options.get('listen')}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
