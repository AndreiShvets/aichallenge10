"""Наблюдатель: снимок из Prometheus, инструменты агента, сводка, пороги и планировщик писем."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings  # noqa: E402
from mailer import Mailer  # noqa: E402
from metrics import METRICS  # noqa: E402
from observer import OBSERVER_TOOLS, find_problems, format_report, snapshot  # noqa: E402
from prometheus import Prometheus  # noqa: E402
from scheduler import ALERT_SUBJECT, DAILY_SUBJECT, REMIND_AFTER, Scheduler  # noqa: E402
from tools import ToolContext, ToolRegistry  # noqa: E402


def series(labels: dict[str, Any], value: float) -> dict[str, Any]:
    return {"metric": labels, "value": [0, str(value)]}


class FakePrometheus:
    """HTTP API Prometheus по заготовкам: ключ — подстрока запроса, значение — готовые серии."""

    def __init__(self, answers: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self.answers = answers or {}
        self.queries: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def do_GET(self) -> None:
                query = parse_qs(urlparse(self.path).query).get("query", [""])[0]
                outer.queries.append(query)
                result = next((items for key, items in outer.answers.items() if key in query), [])
                payload = json.dumps({"status": "success", "data": {"resultType": "vector", "result": result}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def make_settings(**changes: Any) -> Settings:
    base = Settings(host="127.0.0.1", port=0, ollama_url="http://127.0.0.1:11434", local_model="qwen2.5:7b",
                    cloud_model="GigaChat", embed_model="nomic-embed-text", gigachat_credentials="", gigachat_scope="",
                    index_dir=Path("."), openapi_file=Path("."), num_ctx=4096, budget=800, max_tokens=700, retries=2, stub=True)
    return replace(base, **changes)


ANSWERS: dict[str, list[dict[str, Any]]] = {
    "by (status)": [series({"status": "200"}, 90), series({"status": "503"}, 10)],
    'outcome="ok"': [series({"model": "GigaChat"}, 40), series({"model": "qwen2.5:7b"}, 3)],
    'outcome="error"': [series({"model": "GigaChat"}, 2)],
    "by (model, direction)": [series({"model": "GigaChat", "direction": "prompt"}, 10000),
                              series({"model": "GigaChat", "direction": "completion"}, 2000)],
    "llm_cost_rubles_total": [series({"model": "GigaChat"}, 0.78)],
    "by (tool, outcome)": [series({"tool": "search_course", "outcome": "ok"}, 30), series({"tool": "create_note", "outcome": "error"}, 1)],
    "by (kind)": [series({"kind": "write_step"}, 2)],
    "component_up": [series({"component": "local"}, 0), series({"component": "cloud"}, 1)],
    "gigachat_balance_tokens": [series({"model": "GigaChat"}, 245_000_000.0)],
    "histogram_quantile": [series({}, 4.25)],
}


class ObserverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fake = FakePrometheus(ANSWERS)
        self.prom = Prometheus(self.fake.url)

    def tearDown(self) -> None:
        self.fake.stop()

    def test_snapshot_reads_every_number_from_prometheus(self) -> None:
        data = snapshot(self.prom, "24h")
        self.assertEqual((data["http"]["total"], data["http"]["errors_5xx"], data["http"]["error_ratio"]), (100.0, 10.0, 0.1))
        self.assertEqual(data["models"]["calls_ok"], {"GigaChat": 40.0, "qwen2.5:7b": 3.0})
        self.assertEqual(data["models"]["tokens"]["GigaChat|prompt"], 10000.0)
        self.assertEqual(data["models"]["cost_rub_by_model"], {"GigaChat": 0.78})
        self.assertEqual(data["components"], {"local": "недоступен", "cloud": "ok"})
        self.assertEqual(data["balance_tokens"], {"GigaChat": 245_000_000.0})
        self.assertTrue(all("[24h]" in query for query in self.fake.queries if "component_up" not in query and "balance" not in query))

    def test_nan_from_prometheus_becomes_zero_and_valid_json(self) -> None:
        # histogram_quantile без данных отдаёт NaN; в таком виде GigaChat отклоняет результат функции (422).
        self.fake.answers = {**ANSWERS, "histogram_quantile": [series({}, float("nan"))]}
        data = snapshot(self.prom, "1h")
        self.assertEqual((data["http"]["p95_seconds"], data["models"]["p95_seconds"]), (0.0, 0.0))
        self.assertNotIn("NaN", json.dumps(data))

    def test_small_counts_are_not_rounded_to_zero(self) -> None:
        from observer import _count

        self.assertEqual((_count(0.0), _count(0.4), _count(1), _count(90.7)), (0, 1, 1, 91))

    def test_report_is_numbers_only_and_compares_with_previous(self) -> None:
        data = snapshot(self.prom, "24h")
        text = format_report(data, "20.12.2026 20:00 МСК", previous={"http": {"total": 80}, "models": {
            "tokens": {}, "cost_rub_by_model": {"GigaChat": 0.5}}})
        self.assertIn("запросов 100, ошибок 5xx — 10 (10.0%)", text)
        self.assertIn("GigaChat: обращений 42 (ошибок 2), токенов 12 000 (prompt 10 000, completion 2 000), стоимость 0.78 ₽", text)
        self.assertIn("search_course 30 (ok 30)", text)
        self.assertIn("create_note 1 (error 1)", text)
        self.assertIn("local недоступен", text)
        self.assertIn("Баланс GigaChat: GigaChat 245 000 000", text)
        self.assertIn("запросов +20, токенов +12 000, стоимость +0.28 ₽", text)

    def test_problems_follow_thresholds_and_ignore_thin_traffic(self) -> None:
        self.assertEqual(find_problems(self.prom, 0.1, 0, 0), ["доля ошибок 5xx за 10m — 10% (10 из 100 запросов)", "компонент local недоступен"])
        self.fake.answers = {**ANSWERS, "by (status)": [series({"status": "200"}, 2), series({"status": "500"}, 2)]}
        self.assertEqual(find_problems(self.prom, 0.1, 0, 0), ["компонент local недоступен"])  # четыре запроса за окно — шум
        self.fake.answers = {**ANSWERS, "llm_tokens_total[1h]": [series({"model": "GigaChat"}, 150_000)],
                             "gigachat_balance_tokens": [series({"model": "GigaChat"}, 900.0)]}
        problems = find_problems(self.prom, 0.1, 100_000, 1000)
        self.assertIn("расход токенов за час — 150 000 при бюджете 100 000", problems)
        self.assertIn("остаток пакета GigaChat — 900 токенов при пороге 1 000", problems)

    def test_prometheus_down_is_a_problem_not_a_crash(self) -> None:
        dead = Prometheus("http://127.0.0.1:9")
        problems = find_problems(dead, 0.1, 0, 0)
        self.assertEqual(len(problems), 1)
        self.assertTrue(problems[0].startswith("мониторинг недоступен"))
        registry = ToolRegistry(OBSERVER_TOOLS)
        result = registry.execute("service_summary", {"period": "1h"}, ToolContext("d", None, None, None, dead))  # type: ignore[arg-type]
        self.assertFalse(result.ok)
        self.assertTrue(result.summary.startswith("Prometheus недоступен"))
        self.assertIn("не выдумывай цифры", result.data["hint"])
        from observer import Observer

        self.assertEqual(Observer(None).alert_text([problems[0]], dead), "Требует внимания:\n  - " + problems[0])

    def test_observer_tools_in_the_registry(self) -> None:
        registry = ToolRegistry(OBSERVER_TOOLS)
        context = ToolContext("device", None, None, None, self.prom)  # type: ignore[arg-type]
        summary = registry.execute("service_summary", {"period": "1h"}, context)
        self.assertTrue(summary.ok)
        self.assertEqual(summary.data["http"]["total"], 100.0)
        self.assertEqual(registry.execute("tool_usage", {}, context).summary, "вызовов инструментов за 1h: 31")
        budget = registry.execute("budget_status", {}, context)
        self.assertTrue(budget.ok)
        self.assertEqual(budget.data["balance_tokens"], {"GigaChat": 245_000_000.0})
        errors = registry.execute("error_rate", {"period": "7d"}, context)
        self.assertEqual(errors.data["model_errors"], {"GigaChat": 2.0})
        bad = registry.execute("service_summary", {"period": "вчера"}, context)
        self.assertFalse(bad.ok)
        self.assertIn("Период", bad.data["error"])
        missing = registry.execute("budget_status", {}, ToolContext("device", None, None, None, None))  # type: ignore[arg-type]
        self.assertFalse(missing.ok)
        self.assertIn("не настроен", missing.data["error"])

    def test_top_requests_ranks_the_in_memory_log(self) -> None:
        METRICS.recent.clear()
        now = time.time()
        METRICS.record_model("gigachat", "GigaChat", {"prompt_tokens": 10_000, "completion_tokens": 500}, 1.0, "ok", path="/api/chat")
        METRICS.record_model("gigachat", "GigaChat", {"prompt_tokens": 500, "completion_tokens": 50}, 30.0, "ok", path="/api/ask")
        old = METRICS.record_model("gigachat", "GigaChat", {"prompt_tokens": 50_000, "completion_tokens": 500}, 2.0, "ok", path="/api/ask")
        METRICS.recent[-1] = replace(old, ts=now - 3 * 86400)  # ModelCall — frozen dataclass
        registry = ToolRegistry(OBSERVER_TOOLS)
        context = ToolContext("device", None, None, None, self.prom)  # type: ignore[arg-type]
        by_cost = registry.execute("top_requests", {"by": "cost", "period": "24h"}, context)
        self.assertEqual([item["path"] for item in by_cost.data["requests"]], ["/api/chat", "/api/ask"])
        self.assertEqual(by_cost.data["requests"][0]["cost_rub"], 0.6825)
        by_time = registry.execute("top_requests", {"by": "duration", "period": "24h", "limit": 1}, context)
        self.assertEqual((len(by_time.data["requests"]), by_time.data["requests"][0]["seconds"]), (1, 30.0))
        self.assertFalse(registry.execute("top_requests", {"by": "price"}, context).ok)
        METRICS.recent.clear()


class SchedulerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fake = FakePrometheus(ANSWERS)
        self.outbox = Path(tempfile.mkdtemp()) / "outbox.log"
        self.settings = make_settings(report_time="23:59", alert_error_ratio=0.1)  # сводка в тестах инцидентов не мешает
        from observer import Observer

        self.scheduler = Scheduler(self.settings, Prometheus(self.fake.url), Observer(None), Mailer(self.settings, self.outbox),
                                   refresh_balance=lambda: {"GigaChat": 1000.0}, quiet=True)

    def tearDown(self) -> None:
        self.fake.stop()

    def letters(self) -> list[str]:
        return self.outbox.read_text(encoding="utf-8").split("=== ")[1:] if self.outbox.exists() else []

    def test_one_letter_per_incident_and_a_reminder_later(self) -> None:
        now = time.time()
        self.assertEqual(self.scheduler.run_once(now), [ALERT_SUBJECT])
        self.assertEqual(self.scheduler.run_once(now + 60), [])  # те же проблемы — молчим
        self.assertEqual(self.scheduler.run_once(now + REMIND_AFTER + 1), [ALERT_SUBJECT])  # напоминание через 6 часов
        self.fake.answers = {**ANSWERS, "by (status)": [series({"status": "200"}, 50)], "component_up": [series({"component": "local"}, 1)]}
        self.assertEqual(self.scheduler.run_once(now + 2 * REMIND_AFTER), [])
        self.assertIsNone(self.scheduler.alerted)
        self.assertEqual(len(self.letters()), 2)
        self.assertIn("компонент local недоступен", self.letters()[0])
        self.assertIn("запросов 100", self.letters()[0])

    def test_daily_report_waits_for_its_time_and_once_a_day(self) -> None:
        self.fake.answers = {**ANSWERS, "by (status)": [series({"status": "200"}, 50)], "component_up": [series({"component": "local"}, 1)]}
        settings = make_settings(report_time="23:59")
        from observer import Observer

        scheduler = Scheduler(settings, Prometheus(self.fake.url), Observer(None), Mailer(settings, self.outbox), quiet=True)
        noon = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc).timestamp()  # 12:00 МСК
        self.assertEqual(scheduler.run_once(noon), [])
        self.assertEqual(scheduler.run_once(noon + 12 * 3600), [])  # 00:00 следующего дня: время сводки ещё не пришло
        late = noon + 12 * 3600 + 23 * 3600 + 59 * 60  # 23:59 МСК следующего дня
        self.assertEqual(scheduler.run_once(late), [DAILY_SUBJECT])
        self.assertEqual(scheduler.run_once(late + 60), [])
        self.assertEqual(scheduler.run_once(late + 24 * 3600), [DAILY_SUBJECT])
        self.assertEqual(len(self.letters()), 2)

    def test_fresh_health_wins_over_a_stale_gauge(self) -> None:
        # Датчик в Prometheus обновится только следующим сбором: компонент из health() виден сразу.
        probes = []
        self.fake.answers = {**ANSWERS, "by (status)": [series({"status": "200"}, 50)], "component_up": [series({"component": "local"}, 1)]}
        from observer import Observer

        def probe() -> dict[str, Any]:
            probes.append(1)
            return {"status": "degraded", "index": {"chunks": 467}, "local": {"ok": False}, "embedder": {"ok": True},
                    "cloud": {"ok": True}}

        scheduler = Scheduler(self.settings, Prometheus(self.fake.url), Observer(None), Mailer(self.settings, self.outbox),
                              quiet=True, health=probe)
        self.assertEqual(scheduler.run_once(time.time()), [ALERT_SUBJECT])
        self.assertEqual(probes, [1])
        self.assertIn("компонент local недоступен", self.letters()[0])

    def test_balance_refreshes_from_the_api_once_in_six_hours_and_feeds_the_gauge(self) -> None:
        calls = []

        def fetch() -> dict[str, float]:
            calls.append(1)
            return {"GigaChat": 42.0}

        settings = make_settings()
        from observer import Observer

        scheduler = Scheduler(settings, Prometheus(self.fake.url), Observer(None), Mailer(settings, self.outbox), fetch, quiet=True)
        scheduler.update_balance(10_000_000.0)
        scheduler.update_balance(10_003_600.0)
        self.assertEqual(len(calls), 1)
        self.assertIn('gigachat_balance_tokens{model="GigaChat"} 42', METRICS.render())
        scheduler.update_balance(10_025_200.0)  # семь часов спустя: пора обновить из API
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
