"""Нагрузочный прогон сервиса «Ассистент по курсу» и сравнение метрик до/после (w7t4).

Стандартная библиотека. Параллельные запросы из потоков к работающему сервису (VPS или локальная заглушка),
до и после — снимок счётчиков из Prometheus, чтобы стоимость и стабильность считать по одним цифрам.

    python3 w7t4/load_test.py --base http://157.22.189.108 --parallel 6 --repeat 3 --label after
    python3 w7t4/load_test.py --base http://127.0.0.1:8080 --parallel 4 --repeat 2 --unique --label before

Флаг --unique добавляет к вопросу номер — кэш не срабатывает, измеряется цена «холодного» ответа.
Без --prometheus снимки метрик не делаются, таблица строится только по ответам клиента.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
# На сервере скрипт лежит одним файлом вне репозитория: результаты пишутся рядом с ним.
OUT_DIR = ROOT if (ROOT / "w7t1").is_dir() else Path(__file__).resolve().parent


class MetricsError(RuntimeError):
    """Prometheus недоступен или вернул не то, что ждали."""


class Prometheus:
    """Мгновенные запросы к API Prometheus — то же, что backend/prometheus.py, но без импорта из бэкенда:
    скрипт копируется на сервер одним файлом."""

    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def query(self, promql: str) -> list[dict[str, Any]]:
        url = f"{self.base_url}/api/v1/query?" + urllib.parse.urlencode({"query": promql})
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=self.timeout) as response:
                payload = json.loads(response.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise MetricsError(f"Prometheus недоступен: {str(exc)[:120]}") from exc
        if payload.get("status") != "success":
            raise MetricsError(f"Prometheus: {str(payload.get('error'))[:160]}")
        result = (payload.get("data") or {}).get("result") or []
        return result if isinstance(result, list) else []

ASK_QUESTIONS = [
    "Какая тема задания w3t1?",
    "Какой порт у трекера в w4t5?",
    "Что делали в w5t3?",
    "Чем векторный поиск отличается от BM25?",
    "Какие модели сравнивали в w6t1?",
    "Что такое шаг записи в агенте?",
    "Какие инструменты есть у агента-наблюдателя?",
    "Зачем нужна переформулировка запроса?",
]
CHAT_QUESTIONS = [
    "Какая тема задания w7t2?",
    "Спасибо",
    "Что у меня в заметках?",
    "Как состояние сервиса?",
    "Сколько токенов потрачено за последний час?",
]
SNAPSHOTS = {
    "tokens": "sum(llm_tokens_total)",
    "cost": "sum(llm_cost_rubles_total)",
    "model_calls": "sum(llm_requests_total)",
    "model_errors": 'sum(llm_requests_total{outcome="error"})',
    "model_busy": 'sum(llm_requests_total{outcome="busy"})',
    "http": 'sum by (status) (http_requests_total{path=~"/api/(ask|chat|chat/confirm)"})',
    "cache_hits": 'sum(cache_lookups_total{result="hit"})',
    "cache_misses": 'sum(cache_lookups_total{result="miss"})',
    "rejected": "sum by (reason) (requests_rejected_total)",
    "retries": "sum by (kind) (agent_retries_total)",
}


class AppError(RuntimeError):
    """Единственный тип ошибки сценария."""


@dataclass
class Sample:
    kind: str
    question: str
    status: int
    seconds: float
    cached: str
    error: str


@dataclass
class Report:
    label: str
    base: str
    mode: str
    parallel: int
    repeat: int
    unique: bool
    started: str
    wall_seconds: float
    samples: list[dict[str, Any]]
    before: dict[str, Any]
    after: dict[str, Any]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Нагрузочный прогон сервиса и метрики до/после.")
    parser.add_argument("--base", default="http://157.22.189.108", help="Адрес сервиса (Caddy или локальный бэкенд)")
    parser.add_argument("--mode", choices=("ask", "chat", "mixed"), default="mixed")
    parser.add_argument("--parallel", type=int, default=4, help="Одновременных запросов")
    parser.add_argument("--repeat", type=int, default=1, help="Сколько раз пройти список вопросов")
    parser.add_argument("--unique", action="store_true", help="Уникальный номер в каждом вопросе: кэш не срабатывает")
    parser.add_argument("--timeout", type=float, default=90.0, help="Таймаут одного запроса, секунды")
    parser.add_argument("--prometheus", default="", help="URL Prometheus для снимков метрик (например http://127.0.0.1:9090)")
    parser.add_argument("--label", default="run", help="Подпись прогона в отчёте и имени файла")
    return parser.parse_args(argv)  # argparse поддерживает --flag=value и --flag value, неизвестный — ошибка с перечнем


def post(base: str, path: str, body: dict[str, Any], device: str, timeout: float) -> Sample:
    started = time.monotonic()
    request = urllib.request.Request(base + path, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                     headers={"Content-Type": "application/json", "X-Client-Id": device}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
            return Sample(path.rsplit("/", 1)[-1], str(body.get("question") or body.get("message")), response.status,
                          time.monotonic() - started, response.headers.get("X-Cache", ""), "")
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", errors="replace")
        try:
            message = str(json.loads(text).get("error") or "")
        except json.JSONDecodeError:
            message = text[:120]
        return Sample(path.rsplit("/", 1)[-1], str(body.get("question") or body.get("message")), exc.code,
                      time.monotonic() - started, "", message)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return Sample(path.rsplit("/", 1)[-1], str(body.get("question") or body.get("message")), 0,
                      time.monotonic() - started, "", f"сеть: {exc}")


def snapshot(prometheus: Prometheus) -> dict[str, Any]:
    return {name: prometheus.query(query) for name, query in SNAPSHOTS.items()}


def delta(before: dict[str, Any], after: dict[str, Any], name: str, label: str = "") -> float:
    def total(series: Any) -> float:
        if not isinstance(series, list):
            return 0.0
        return sum(float(item["value"][1]) for item in series
                   if not label or item.get("metric", {}).get("status", item.get("metric", {}).get("reason")) == label)
    return total(after.get(name)) - total(before.get(name))


def percentile(values: list[float], share: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(share * (len(ordered) - 1))))]


def run(args: argparse.Namespace) -> Report:
    run_id = datetime.now().strftime("%H%M%S")
    questions: list[tuple[str, str]] = []
    for round_number in range(args.repeat):
        if args.mode in ("ask", "mixed"):
            questions += [("ask", f"{q} (запрос {round_number + 1})" if args.unique else q) for q in ASK_QUESTIONS]
        if args.mode in ("chat", "mixed"):
            questions += [("chat", f"{q} (запрос {round_number + 1})" if args.unique else q) for q in CHAT_QUESTIONS]
    prometheus = Prometheus(args.prometheus) if args.prometheus else None
    before = snapshot(prometheus) if prometheus else {}
    lock = threading.Lock()
    samples: list[Sample] = []

    def worker(index: int) -> None:
        # Устройство своё у каждого потока: лимит на устройство не смешивается с нагрузкой соседей.
        device = f"loadtest-{run_id}-{index:04d}"
        while True:
            with lock:
                if not questions:
                    return
                kind, question = questions.pop(0)
            if kind == "ask":
                sample = post(args.base, "/api/ask", {"question": question}, device, args.timeout)
            else:
                sample = post(args.base, "/api/chat", {"message": question}, device, args.timeout)
            with lock:
                samples.append(sample)
                print(f"  [{len(samples):3d}] {sample.kind:4s} {sample.status:3d} {sample.seconds:5.1f}s "
                      f"{sample.cached or '-':4s} {sample.question[:40]}", flush=True)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(worker, range(args.parallel)))
    wall = time.monotonic() - started
    time.sleep(2)  # счётчики пишутся до ответа, но снимок берём после последнего запроса
    after = snapshot(prometheus) if prometheus else {}
    return Report(args.label, args.base, args.mode, args.parallel, args.repeat, args.unique,
                  datetime.now().isoformat(timespec="seconds"), wall, [asdict(item) for item in samples], before, after)


def print_report(report: Report) -> None:
    rows: list[tuple[str, ...]] = []
    by_status: dict[int, int] = {}
    for item in report.samples:
        by_status[item["status"]] = by_status.get(item["status"], 0) + 1
    latencies = [item["seconds"] for item in report.samples]
    hits = sum(1 for item in report.samples if item["cached"] == "hit")
    print(f"\nПрогон «{report.label}»: {report.base}, режим {report.mode}, потоков {report.parallel}, "
          f"раундов {report.repeat}, уникальные вопросы: {'да' if report.unique else 'нет'}")
    print_table(("Показатель", "Значение"), [
        ("Запросов", str(len(report.samples))),
        ("Статусы", ", ".join(f"{status}: {count}" for status, count in sorted(by_status.items()))),
        ("Ошибки (429/5xx/сеть)", str(sum(count for status, count in by_status.items() if status == 429 or status >= 500 or status == 0))),
        ("Из кэша (X-Cache: hit)", f"{hits} ({hits / len(report.samples):.0%})" if report.samples else "0"),
        ("p50 / p95 / max, с", f"{percentile(latencies, 0.5):.1f} / {percentile(latencies, 0.95):.1f} / {max(latencies, default=0):.1f}"),
        ("Общее время, с", f"{report.wall_seconds:.1f}"),
    ])
    for kind in ("ask", "chat"):
        values = [item["seconds"] for item in report.samples if item["kind"] == kind]
        if values:
            rows.append((kind, str(len(values)), f"{percentile(values, 0.5):.1f}", f"{percentile(values, 0.95):.1f}",
                         f"{max(values):.1f}", str(sum(1 for item in report.samples if item["kind"] == kind and item["cached"] == "hit"))))
    if rows:
        print_table(("Вид", "Запросов", "p50, с", "p95, с", "max, с", "Из кэша"), rows)
    errors: dict[str, int] = {}
    for item in report.samples:
        if item["error"]:
            key = f"{item['status']}: {item['error'][:90]}"
            errors[key] = errors.get(key, 0) + 1
    if errors:
        print("\nЧто получил пользователь при отказе:")
        print_table(("Статус и текст", "Сколько раз"), [(text, str(count)) for text, count in errors.items()])
    if report.before:
        tokens = delta(report.before, report.after, "tokens")
        cost = delta(report.before, report.after, "cost")
        calls = delta(report.before, report.after, "model_calls")
        n = max(1, len(report.samples))
        print("\nМетрики Prometheus за прогон (дельта):")
        print_table(("Метрика", "Дельта", "На запрос"), [
            ("Обращений к моделям", f"{calls:.0f}", f"{calls / n:.2f}"),
            ("Токены моделей", f"{tokens:.0f}", f"{tokens / n:.0f}"),
            ("Стоимость, ₽ (оценка)", f"{cost:.4f}", f"{cost / n:.4f}"),
            ("Ошибки моделей", f"{delta(report.before, report.after, 'model_errors'):.0f}", ""),
            ("Отказы очереди (busy)", f"{delta(report.before, report.after, 'model_busy'):.0f}", ""),
            ("Кэш: hit / miss", f"{delta(report.before, report.after, 'cache_hits'):.0f} / {delta(report.before, report.after, 'cache_misses'):.0f}", ""),
            ("Отклонено лимитами/очередью", f"{delta(report.before, report.after, 'rejected'):.0f}", ""),
            ("Повторы агента", f"{delta(report.before, report.after, 'retries'):.0f}", ""),
        ])
        http_rows = []
        for item in report.after.get("http", []):
            status = item.get("metric", {}).get("status", "?")
            before_value = next((float(other["value"][1]) for other in report.before.get("http", [])
                                 if other.get("metric", {}).get("status") == status), 0.0)
            http_rows.append((status, f"{float(item['value'][1]) - before_value:.0f}"))
        if http_rows:
            print_table(("HTTP-статус API", "Дельта"), sorted(http_rows))


def print_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    widths = [max(len(header), *(len(row[index]) for row in rows)) if rows else len(header)
              for index, header in enumerate(headers)]
    template = "  ".join(f"{{:<{width}}}" for width in widths)
    print(template.format(*headers))
    print(template.format(*("-" * width for width in widths)))
    for row in rows:
        print(template.format(*row))


def export(report: Report) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    target = OUT_DIR / f"w7t4_load_{re.sub(r'[^A-Za-z0-9_-]+', '_', report.label)}_{stamp}"
    target.with_suffix(".json").write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    with target.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(("kind", "question", "status", "seconds", "cached", "error"))
        for item in report.samples:
            writer.writerow([item["kind"], item["question"], item["status"], f"{item['seconds']:.3f}", item["cached"], item["error"]])
    print(f"\nРезультаты: {target}.json, {target}.csv")
    return target


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    args = parse_args(sys.argv[1:])
    try:
        report = run(args)
    except MetricsError as exc:
        raise AppError(f"Prometheus недоступен: {exc}") from exc
    print_report(report)
    export(report)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AppError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        sys.exit(1)
