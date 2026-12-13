"""Прогон набора запросов через гибридный конвейер и отчёт: кто ответил, что ушло, что осталось.

Запуск:
  python3 main.py bench                              # режим «авто», облако — GigaChat
  python3 main.py bench --cloud veai --tag veai       # тот же набор, каскад уходит в Veai
  python3 main.py bench --mode cloud --tag all_cloud  # калибровка: всё (кроме приватного) в облако
  python3 main.py bench --gateway unix:/tmp/w6t5_gateway.sock --tag offline   # без сети

Для каждого запроса фиксируются маршрут и его причина, кто ответил в итоге, верность,
объём данных в символах и токенах. Объём ушедшего в облако берётся из журнала шлюза:
клиент может ошибиться, журнал — нет.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import hybrid
from hybrid import CASCADE, CLOUD, Environment, LOCAL, Outcome, refresh_cloud
from llm import LlmError

PROJECT_DIR = Path(__file__).resolve().parent
REQUESTS_FILE = PROJECT_DIR / "requests.json"
DEFAULT_RESULTS_DIR = PROJECT_DIR / "results"
PRICES_FILE = PROJECT_DIR.parent / "ai_models_prices.json"
CATEGORIES = ("private", "simple", "complex", "general")
CATEGORY_NAMES = {"private": "приватный", "simple": "простой", "complex": "сложный", "general": "вне базы"}
WHO = {LOCAL: "локально", CLOUD: "облако"}


class BenchError(RuntimeError):
    """Набор запросов не читается или цены не найдены."""


@dataclass(frozen=True)
class Request:
    id: str
    category: str
    route_expected: str  # local | cascade | cloud: куда запрос должен уйти по замыслу набора
    answer_expected: str | None  # local | cloud: кто должен ответить в итоге; None — допустим любой
    source: str | None
    question: str
    expected: list[list[str]]


def load_requests(path: Path, only: str = "", count: int | None = None) -> list[Request]:
    if not path.is_file():
        raise BenchError(f"Нет файла с запросами: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    requests = [Request(str(item["id"]), item["category"], item["route_expected"], item.get("answer_expected"),
                        item.get("source"), item["question"],
                        [[str(variant) for variant in group] for group in item.get("expected", [])])
                for item in raw]
    bad = sorted({item.category for item in requests} - set(CATEGORIES))
    if bad:
        raise BenchError(f"Неизвестные категории в {path.name}: {', '.join(bad)}")
    if only:
        requests = [item for item in requests if item.category == only]
    return requests[:count] if count is not None else requests


def prices() -> dict[str, Any]:
    """Ставки из общего прайса репозитория. Veai тарифицирует минуты, а не токены."""
    data = json.loads(PRICES_FILE.read_text(encoding="utf-8"))
    return {"gigachat_rub_per_1m": float(data["models"]["GigaChat"]["rub_per_1m"]),
            "veai_minute_rub": float(data["veai_minute_rub"]["personal"]),
            "veai_tariff": "личный тариф, оценка"}


def gateway_snapshot(environment: Environment) -> dict[str, Any] | None:
    try:
        return environment.gateway.stats() if environment.gateway is not None else None
    except LlmError:
        return None


def usage_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    """Что шлюз отправил за время прогона — по его журналу."""
    if not before or not after:
        return {}
    providers = {name: {"calls": cell["calls"] - before.get("providers", {}).get(name, {}).get("calls", 0),
                        "prompt_tokens": cell["prompt_tokens"] - before.get("providers", {}).get(name, {}).get("prompt_tokens", 0),
                        "completion_tokens": cell["completion_tokens"] - before.get("providers", {}).get(name, {}).get("completion_tokens", 0),
                        "seconds": round(cell["seconds"] - before.get("providers", {}).get(name, {}).get("seconds", 0.0), 3)}
                 for name, cell in after.get("providers", {}).items()}
    return {"calls": sum(cell["calls"] for cell in providers.values()), "providers": providers,
            "chars_sent": after.get("chars_sent", 0) - before.get("chars_sent", 0),
            "blocked": after.get("blocked", 0) - before.get("blocked", 0)}


def row_of(request: Request, outcome: Outcome) -> dict[str, Any]:
    correct = hybrid.correct(outcome, request.expected)
    # Маршрут — то, что решает маршрутизатор до генерации; ответивший — то, что вышло в итоге
    # (для простого вопроса маршрутизатор заранее не знает, справится ли локальная модель).
    route_ok = outcome.route == {"local": LOCAL, "cascade": CASCADE, "cloud": CLOUD}[request.route_expected]
    answer_ok = (None if request.answer_expected is None or outcome.error
                 else outcome.answered_by == request.answer_expected)
    return {
        "id": request.id, "category": request.category, "route_expected": request.route_expected,
        "answer_expected": request.answer_expected,
        "question": request.question, "route": outcome.route, "route_ok": route_ok, "answer_ok": answer_ok,
        "answered_by": outcome.answered_by, "model": outcome.model, "route_reason": outcome.route_reason,
        "correct": correct, "private": outcome.private, "left_device": outcome.left_device,
        "sent_chars": outcome.sent_chars, "kept_chars": outcome.kept_chars,
        "local_tokens": outcome.local_tokens, "cloud_tokens": outcome.cloud_tokens,
        "cloud_seconds": round(outcome.cloud_seconds, 3), "local_attempts": outcome.local_attempts,
        "local_failures": outcome.local_failures, "refused": outcome.refused, "text": outcome.text,
        "quotes": outcome.quotes, "error": outcome.error, "seconds": round(outcome.seconds, 2),
    }


def summarize(rows: list[dict[str, Any]], rate: dict[str, Any], usage: dict[str, Any]) -> dict[str, Any]:
    done = [row for row in rows if not row["error"]]
    local = [row for row in done if row["answered_by"] == LOCAL]
    cloud = [row for row in done if row["answered_by"] == CLOUD]
    judged = [row for row in done if row["correct"] is not None]

    def cost(tokens: int, seconds: float) -> float:
        return round(tokens / 1e6 * rate["gigachat_rub_per_1m"] + seconds / 60 * rate["veai_minute_rub"], 4)

    by_category: dict[str, dict[str, Any]] = {}
    for category in CATEGORIES:
        group = [row for row in rows if row["category"] == category]
        by_category[category] = {
            "total": len(group),
            "local": sum(row["answered_by"] == LOCAL for row in group),
            "cloud": sum(row["answered_by"] == CLOUD for row in group),
            "route_ok": sum(bool(row["route_ok"]) for row in group),
            "answer_ok": sum(row["answer_ok"] is True for row in group),
            "answer_judged": sum(row["answer_ok"] is not None for row in group),
            "correct": sum(bool(row["correct"]) for row in group),
            "judged": sum(row["correct"] is not None for row in group),
        }
    gigachat_tokens = sum(row["cloud_tokens"] for row in cloud if "gigachat" in row["model"].lower())
    veai_seconds = sum(row["cloud_seconds"] for row in cloud if "veai" in row["model"].lower())
    return {
        "requests": len(rows),
        "local": len(local),
        "cloud": len(cloud),
        "cloud_direct": sum(row["route"] == CLOUD for row in cloud),
        "cloud_after_local_failure": sum(row["route"] == CASCADE for row in cloud),
        "local_share": round(len(local) / len(done), 3) if done else None,
        "errors": len(rows) - len(done),
        "route_agreed": sum(bool(row["route_ok"]) for row in rows),
        "answers_agreed": sum(row["answer_ok"] is True for row in rows),
        "answers_judged": sum(row["answer_ok"] is not None for row in rows),
        "correct": sum(bool(row["correct"]) for row in done),
        "judged": len(judged),
        "correct_local": sum(bool(row["correct"]) for row in local),
        "judged_local": sum(row["correct"] is not None for row in local),
        "correct_cloud": sum(bool(row["correct"]) for row in cloud),
        "judged_cloud": sum(row["correct"] is not None for row in cloud),
        "refused": sum(bool(row["refused"]) for row in done),
        "private": sum(bool(row["private"]) for row in rows),
        "private_left_device": sum(bool(row["private"]) and bool(row["left_device"]) for row in rows),
        "by_category": by_category,
        "chars_kept": sum(row["kept_chars"] for row in done if not row["left_device"]),
        "chars_kept_private": sum(row["kept_chars"] for row in done if not row["left_device"] and row["private"]),
        "chars_sent": sum(row["sent_chars"] for row in done),
        "local_tokens": sum(row["local_tokens"] for row in done),
        "cloud_tokens": sum(row["cloud_tokens"] for row in cloud),
        "gigachat_tokens": gigachat_tokens,
        "veai_seconds": round(veai_seconds, 1),
        "cloud_rub": cost(gigachat_tokens, veai_seconds),
        "local_attempts": sum(row["local_attempts"] for row in local),
        "seconds": round(sum(row["seconds"] for row in rows), 1),
        "gateway": usage,
    }


def progress(row: dict[str, Any]) -> str:
    mark = {True: "верно", False: "неверно", None: "—"}[row["correct"]]
    where = WHO.get(row["answered_by"], "ошибка")
    data = f"ушло {row['sent_chars']} симв." if row["left_device"] else f"осталось {row['kept_chars']} симв."
    return (f"[{row['id']}] {CATEGORY_NAMES[row['category']]:<9} {where:<9} {mark:<8} "
            f"{data:<22} {row['seconds']:.1f} с | {row['route_reason'][:90]}" if not row["error"]
            else f"[{row['id']}] ОШИБКА: {row['error'][:120]}")


def report_table(rows: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    headers = ["id", "категория", "маршрут", "кто ответил", "верно", "ушло, симв.", "осталось, симв.", "с"]
    table = [[row["id"], CATEGORY_NAMES[row["category"]], row["route"], WHO.get(row["answered_by"], "ошибка"),
              {True: "да", False: "нет", None: "—"}[row["correct"]],
              str(row["sent_chars"]) if row["left_device"] else "0",
              str(row["kept_chars"]) if not row["left_device"] else "0", str(row["seconds"])]
             for row in rows]
    return headers, table


def totals_line(summary: dict[str, Any]) -> str:
    return (f"Запросов {summary['requests']}: локально {summary['local']}, в облаке {summary['cloud']} "
            f"(прямо {summary['cloud_direct']}, после провала локальной {summary['cloud_after_local_failure']}), "
            f"ошибок {summary['errors']}.")


def print_summary(summary: dict[str, Any], rate: dict[str, Any]) -> None:
    print(f"\n{totals_line(summary)}")
    print(f"Доля локальных: {summary['local_share']:.0%}. Маршрут совпал с замыслом: "
          f"{summary['route_agreed']} из {summary['requests']}; ответивший — {summary['answers_agreed']} "
          f"из {summary['answers_judged']} проверяемых.")
    print(f"Верных ответов: {summary['correct']} из {summary['judged']} проверяемых "
          f"(локально {summary['correct_local']} из {summary['judged_local']}, "
          f"в облаке {summary['correct_cloud']} из {summary['judged_cloud']}); отказов {summary['refused']}.")
    print(f"Приватные запросы: {summary['private']}, покинули устройство: {summary['private_left_device']}.")
    print(f"Не покинули устройство: {summary['chars_kept']} символов вопроса и контекста "
          f"({summary['chars_kept_private']} из них приватные).")
    print(f"Ушло в облако: {summary['chars_sent']} символов (по журналу шлюза: "
          f"{summary['gateway'].get('chars_sent', '—')} в {summary['gateway'].get('calls', '—')} вызовах, "
          f"заблокировано {summary['gateway'].get('blocked', '—')}).")
    print(f"Стоимость облака: {summary['gigachat_tokens']} токенов GigaChat и {summary['veai_seconds']} с Veai "
          f"≈ {summary['cloud_rub']:.2f} ₽. Локальная модель: {summary['local_tokens']} токенов, бесплатно.")
    print("Категория        всего  локально  облако  маршрут  ответивший  верных")
    for category in CATEGORIES:
        cell = summary["by_category"][category]
        print(f"{CATEGORY_NAMES[category]:<16} {cell['total']:>5}  {cell['local']:>8}  {cell['cloud']:>6}  "
              f"{cell['route_ok']:>7}  {cell['answer_ok']} из {cell['answer_judged']:<9}  {cell['correct']} из {cell['judged']}")


def save(report: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    columns = ["id", "category", "route_expected", "answer_expected", "route", "route_ok", "answer_ok", "answered_by", "model", "correct", "private",
               "left_device", "sent_chars", "kept_chars", "local_tokens", "cloud_tokens", "cloud_seconds",
               "local_attempts", "local_failures", "refused", "seconds", "error", "route_reason", "question", "text"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([json.dumps(row[name], ensure_ascii=False) if isinstance(row[name], (list, dict))
                             else "" if row[name] is None else row[name] for name in columns])


def run(environment: Environment, requests: list[Request], tag: str, out_dir: Path,
        print_table: Callable[[list[str], list[list[str]]], None]) -> dict[str, Any]:
    refresh_cloud(environment)
    rate = prices()
    before = gateway_snapshot(environment)
    started = datetime.now()
    rows: list[dict[str, Any]] = []
    stamp = started.strftime("%Y-%m-%d_%H-%M-%S")
    path = out_dir / f"w6t5_{tag}_{stamp}.json"
    print(f"Режим: {environment.settings.mode}; облако: {environment.settings.cloud}; "
          f"{environment.offline_reason or 'облако доступно'}. Запросов: {len(requests)}.", flush=True)
    try:
        for request in requests:
            row = row_of(request, hybrid.answer(request.question, environment))
            rows.append(row)
            print(progress(row), flush=True)
            save({"rows": rows}, path)
    except KeyboardInterrupt:
        print("\nПрервано: сохранено то, что успело выполниться.", file=sys.stderr, flush=True)
    report = {
        "tag": tag, "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "mode": environment.settings.mode, "cloud": environment.settings.cloud,
        "model": environment.settings.model, "budget": environment.settings.budget,
        "num_ctx": environment.settings.num_ctx, "offline_reason": environment.offline_reason,
        "cloud_state": environment.cloud, "rate": rate, "rows": rows,
        "summary": summarize(rows, rate, usage_delta(before, gateway_snapshot(environment))),
    }
    save(report, path)
    save_csv(rows, path.with_suffix(".csv"))
    headers, table = report_table(rows)
    print_table(headers, table)
    print_summary(report["summary"], rate)
    print(f"Результаты: {path.name}, {path.with_suffix('.csv').name}", flush=True)
    return report
