"""Гибридный ассистент «локально + облако»: приложение, которое само решает, какую модель взять.

Запуск (шлюз должен быть запущен: python3 gateway.py):
  python3 main.py                          # диалог: вопрос → [кому он ушел] → ответ
  python3 main.py ask "Какой порт слушает сервер chain в w4t5?"
  python3 main.py bench                    # 20 запросов разной сложности и отчёт
  python3 main.py bench --mode cloud --tag all_cloud     # калибровка: всё в облако
  python3 main.py --gateway unix:/tmp/w6t5_gateway.sock  # шлюз в изолированной сети — режим офлайна

В диалоге: /status — состояние и причина текущего режима, /mode auto|local|cloud, /cloud gigachat|veai,
/stats — сколько ушло в облако и сколько осталось на устройстве, /exit.

Ключ облака в приложении нет: оно знает только адрес шлюза и файл с токеном сессии.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import bench
import hybrid
from hybrid import CASCADE, CLOUD, CLOUD_LABELS, LOCAL, MODES, Environment, Outcome, Settings, build_environment, refresh_cloud
from llm import DEFAULT_GATEWAY, DEFAULT_TOKEN_FILE, CLOUD_PROVIDERS, GatewayClient, LlmError
from retrieval import RetrievalError

COMMANDS = ("/help", "/status", "/mode", "/cloud", "/stats", "/exit")
MODE_NAMES = {"auto": "авто", "local": "только локально", "cloud": "только облако"}
ROUTE_NAMES = {"local": "локально", "cascade": "каскад", "cloud": "облако"}
OPTION_HELP = (
    ("--gateway ADDR", f"адрес шлюза: http://127.0.0.1:8765 или unix:/путь (по умолчанию {DEFAULT_GATEWAY})"),
    ("--token-file PATH", "файл с токеном сессии шлюза (по умолчанию .gateway/session.token)"),
    ("--mode NAME", "auto (по умолчанию), local или cloud"),
    ("--cloud NAME", f"провайдер облака: {', '.join(CLOUD_PROVIDERS)} (по умолчанию gigachat)"),
    ("--model NAME", "локальная модель (по умолчанию qwen2.5:7b)"),
    ("--num-ctx N", "окно контекста локальной модели (по умолчанию 4096)"),
    ("--budget LVL", "бюджет на чанки: full или число токенов (по умолчанию 500)"),
    ("--retries N", "сколько раз перезапрашивать ответ при ошибке формата (по умолчанию 2)"),
    ("--max-tokens N", "лимит ответа в токенах (по умолчанию 700)"),
    ("--tag NAME", "метка файла результатов bench (по умолчанию auto)"),
    ("--out DIR", "каталог результатов bench (по умолчанию results/)"),
    ("--count N", "только первые N запросов набора"),
    ("--only CATEGORY", "private, simple, complex или general"),
    ("--requests PATH", "файл с запросами для bench (по умолчанию requests.json; router_check.json — контрольный набор)"),
)


class AppError(RuntimeError):
    """Ошибка запуска: неверные аргументы, нет индекса или набора запросов."""


@dataclass(frozen=True)
class Options:
    command: str = "dialog"  # dialog | ask | bench
    question: str = ""
    gateway: str = DEFAULT_GATEWAY
    token_file: Path = DEFAULT_TOKEN_FILE
    mode: str = "auto"
    cloud: str = "gigachat"
    model: str = "qwen2.5:7b"
    num_ctx: int = 4096
    budget: str = "500"
    retries: int = 2
    max_tokens: int = 700
    tag: str = "auto"
    out_dir: Path = bench.DEFAULT_RESULTS_DIR
    count: int | None = None
    only: str = ""
    requests: Path = bench.REQUESTS_FILE


def parse_args(argv: list[str]) -> Options:
    flags, positional = _split(argv)
    # Ключи — имя флага без подстановки значения: сам флаг приходит из командной строки.
    known = {name.split()[0] for name, _ in OPTION_HELP}
    values: dict[str, list[str]] = {name.split()[0]: [] for name, _ in OPTION_HELP}
    for name, value in flags:
        if name not in known:
            raise AppError(f"Неизвестный аргумент: {name}. Доступные: " + ", ".join(sorted(known)))
        if value is None:
            raise AppError(f"Не хватает значения для {name}. Доступные: " + ", ".join(sorted(known)))
        values[name].append(value)
    doubled = [name for name, given in values.items() if len(given) > 1]
    if doubled:
        raise AppError(f"{doubled[0]} указан дважды.")

    def one(name: str, default: Any, convert: Callable[[str], Any] | None = None) -> Any:
        given = values[name]
        return convert(given[0]) if given and convert is not None else (given[0] if given else default)

    def integer(name: str) -> Callable[[str], int]:
        def convert(text: str) -> int:
            if not text.isascii() or not text.isdecimal() or int(text) < 1:
                raise AppError(f"После {name} должно быть положительное целое число, получено «{text}».")
            return int(text)
        return convert

    options = Options(
        gateway=one("--gateway", DEFAULT_GATEWAY), token_file=Path(one("--token-file", str(DEFAULT_TOKEN_FILE))).expanduser(),
        mode=one("--mode", "auto"), cloud=one("--cloud", "gigachat"), model=one("--model", "qwen2.5:7b"),
        num_ctx=one("--num-ctx", 4096, integer("--num-ctx")), budget=one("--budget", "500"),
        retries=one("--retries", 2, integer("--retries")), max_tokens=one("--max-tokens", 700, integer("--max-tokens")),
        tag=one("--tag", "auto"), out_dir=Path(one("--out", str(bench.DEFAULT_RESULTS_DIR))).expanduser(),
        count=one("--count", None, integer("--count")), only=one("--only", "").lower(),
        requests=Path(one("--requests", str(bench.REQUESTS_FILE))).expanduser(),
    )
    if options.mode not in MODES:
        raise AppError(f"--mode должно быть одним из: {', '.join(MODES)}.")
    if options.cloud not in CLOUD_PROVIDERS:
        raise AppError(f"--cloud должно быть одним из: {', '.join(CLOUD_PROVIDERS)}.")
    if options.budget != "full" and not options.budget.isdecimal():
        raise AppError("--budget: full или число токенов.")
    if options.only and options.only not in bench.CATEGORIES:
        raise AppError(f"--only должно быть одним из: {', '.join(bench.CATEGORIES)}.")
    if positional:
        if positional[0] not in ("ask", "route", "bench"):
            raise AppError(f"Неизвестная команда: {positional[0]}. Доступны: ask «вопрос», route «вопрос», bench; "
                           "без команды — диалог.")
        options = replace(options, command=positional[0], question=" ".join(positional[1:]))
    if options.command in ("ask", "route") and not options.question:
        raise AppError(f"После {options.command} нужен вопрос в кавычках.")
    if options.command == "dialog" and (options.count is not None or options.only):
        raise AppError("--count и --only относятся к bench.")
    return options


def _split(argv: list[str]) -> tuple[list[tuple[str, str | None]], list[str]]:
    """--flag value и --flag=value → (флаг, значение); флаг без значения → (флаг, None); прочее — позиционное."""
    flags: list[tuple[str, str | None]] = []
    positional: list[str] = []
    args = list(argv)
    while args:
        arg = args.pop(0)
        if not arg.startswith("--"):
            positional.append(arg)
        elif "=" in arg:
            flags.append(tuple(arg.split("=", 1)))
        elif args and not args[0].startswith("--"):
            flags.append((arg, args.pop(0)))
        else:
            flags.append((arg, None))
    return flags, positional


def settings_of(options: Options) -> Settings:
    return Settings(options.mode, options.cloud, options.model, options.num_ctx, options.budget, options.max_tokens,
                    options.retries)


def status_lines(environment: Environment) -> list[str]:
    """Состояние режимов так, чтобы было видно, кто сейчас отвечает и почему."""
    settings = environment.settings
    lines = [f"Режим: {MODE_NAMES[settings.mode]}. Локальная модель: {settings.model} "
             f"(окно {settings.num_ctx}, бюджет {settings.budget})."]
    if environment.gateway is None:
        lines.append("Шлюз облака: не настроен.")
    else:
        state = environment.cloud or {}
        if not state:
            # Шлюз молчит — о ключах и сети ничего не известно, писать «нет ключей» было бы выдумкой.
            lines.append(f"Шлюз облака: {environment.gateway.url} — не отвечает.")
        else:
            online = state.get("online") or {}
            detail = ", ".join(f"{CLOUD_LABELS[name]}: {'сеть есть' if up else 'сети нет'}"
                               for name, up in online.items()) or "нет ключей"
            lines.append(f"Шлюз облака: {environment.gateway.url} — отвечает; {detail}.")
    if environment.offline_reason:
        lines.append(f"ОБЛАКО НЕДОСТУПНО — {environment.offline_reason}. Отвечает только локальная модель.")
    else:
        lines.append(f"Каскад: локальная модель, при провале проверки — {CLOUD_LABELS[settings.cloud]}. "
                     "Приватные данные не уходят в облако ни при каком исходе.")
    return lines


def show(outcome: Outcome) -> None:
    print(f"\n[{outcome.label} · {outcome.seconds:.1f} с]")
    if outcome.error:
        return
    if outcome.text:
        print(outcome.text)
    for quote in outcome.quotes:
        mark = "дословно" if quote["verified"] else "не найдено дословно"
        print(f"  • {quote['source']} | {quote['section'] or '—'}: «{quote['quote'][:120]}» ({mark})")
    if outcome.left_device:
        print(f"  в облако отправлено символов: {outcome.sent_chars}")
    elif outcome.kept_chars:
        print(f"  данные остались на устройстве: {outcome.kept_chars} символов")


def session_stats(outcomes: list[Outcome]) -> str:
    local = [item for item in outcomes if item.answered_by == LOCAL]
    cloud = [item for item in outcomes if item.answered_by == CLOUD]
    kept = sum(item.kept_chars for item in local)
    lines = [f"Вопросов за сеанс: {len(outcomes)} — локально {len(local)}, в облаке {len(cloud)}, "
             f"ошибок {sum(bool(item.error) for item in outcomes)}.",
             f"Ушло в облако: {sum(item.sent_chars for item in cloud)} символов в {len(cloud)} запросах.",
             f"Осталось на устройстве: {kept} символов, из них приватных: "
             f"{sum(item.kept_chars for item in local if item.private)}.",
             f"Токены: локальная модель {sum(item.local_tokens for item in local)}, "
             f"облако {sum(item.cloud_tokens for item in cloud)}."]
    return "\n".join(lines)


def dialog(environment: Environment) -> int:
    print("Гибридный ассистент w6t5: локальная модель и облако через шлюз.")
    for line in status_lines(environment):
        print("  " + line)
    print("Команды: /status, /mode auto|local|cloud, /cloud gigachat|veai, /stats, /exit. Иначе — вопрос.")
    history: list[Outcome] = []
    while True:
        try:
            question = input("\nвопрос> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question in ("/exit", "/quit"):
            return 0
        if question == "/help":
            print("Команды: /status, /mode auto|local|cloud, /cloud gigachat|veai, /stats, /exit. Иначе — вопрос.")
            continue
        if question.startswith("/mode"):
            mode = question.split(maxsplit=1)[1].strip() if " " in question else ""
            if mode not in MODES:
                print(f"Использование: /mode {'|'.join(MODES)}")
                continue
            environment.settings = replace(environment.settings, mode=mode)
            refresh_cloud(environment)
            for line in status_lines(environment):
                print("  " + line)
            continue
        if question.startswith("/cloud"):
            cloud = question.split(maxsplit=1)[1].strip() if " " in question else ""
            if cloud not in CLOUD_PROVIDERS:
                print(f"Использование: /cloud {'|'.join(CLOUD_PROVIDERS)}")
                continue
            environment.settings = replace(environment.settings, cloud=cloud)
            refresh_cloud(environment)
            for line in status_lines(environment):
                print("  " + line)
            continue
        if question == "/status":
            refresh_cloud(environment)
            for line in status_lines(environment):
                print("  " + line)
            continue
        if question == "/stats":
            print(session_stats(history))
            if environment.gateway is not None:
                try:
                    stats = environment.gateway.stats()
                    print(f"По журналу шлюза (за всё время его работы): отправлено {stats.get('chars_sent')} символов "
                          f"в {stats.get('forwarded')} вызовах, заблокировано {stats.get('blocked')}, "
                          f"ошибок облака {stats.get('errors')}.")
                except LlmError as exc:
                    print(f"Журнал шлюза недоступен: {exc}")
            continue
        if question.startswith("/"):
            print(f"Неизвестная команда. Доступны: {', '.join(COMMANDS)}.")
            continue
        # Связь проверяется перед каждым вопросом: пропажа сети видна сразу, а не после первой же ошибки.
        refresh_cloud(environment)
        outcome = hybrid.answer(question, environment)
        history.append(outcome)
        show(outcome)


def print_table(headers: list[str], rows: list[list[str]]) -> None:
    """Таблица с выравниванием по ширине колонки — без внешних библиотек."""
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(str(cell)))
    print("  " + "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)).rstrip())
    print("  " + "  ".join("-" * width for width in widths))
    for row in rows:
        print("  " + "  ".join(str(cell).ljust(widths[index]) for index, cell in enumerate(row)).rstrip())


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        options = parse_args(sys.argv[1:])
        gateway = GatewayClient(options.gateway, options.token_file)
        environment = build_environment(settings_of(options), gateway)
        refresh_cloud(environment)
        if options.command == "bench":
            requests = bench.load_requests(options.requests, options.only, options.count)
            if not requests:
                raise AppError("В выбранной категории нет запросов.")
            options.out_dir.mkdir(parents=True, exist_ok=True)
            bench.run(environment, requests, options.tag, options.out_dir, print_table)
            return 0
        if options.command == "route":
            # Решение без генерации: показать правило на конкретном вопросе стоит долю секунды.
            decision = hybrid.plan(options.question, environment)
            features = decision.features
            name = ROUTE_NAMES[decision.route]
            print(f"{name}: {decision.reason.removeprefix(name + ': ')}")
            print(f"  Промпт с контекстом: {features.prompt_tokens} токенов из {environment.settings.num_ctx}; "
                  f"в документах: {'найден' if features.context_found else 'не найден'} "
                  f"(косинус {decision.docs.best_cosine:.2f}, BM25 {decision.docs.bm25_top:.1f}); "
                  f"в заметках: косинус {decision.notes.best_cosine:.2f}.")
            return 0
        if options.command == "ask":
            outcome = hybrid.answer(options.question, environment)
            show(outcome)
            return 1 if outcome.error else 0
        return dialog(environment)
    except (AppError, bench.BenchError, RetrievalError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nПрервано.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
