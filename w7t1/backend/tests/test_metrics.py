"""Метрики без библиотек: экспозиция, стоимость по тарифу, журнал обращений к моделям."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import metrics as metrics_module  # noqa: E402
from metrics import Counter, Gauge, Histogram, Metrics, Registry  # noqa: E402
from pricing import cost_rub, rates  # noqa: E402


def line(text: str, prefix: str) -> str:
    return next(item for item in text.splitlines() if item.startswith(prefix))


class RegistryTest(unittest.TestCase):
    def test_render_follows_the_prometheus_text_format(self) -> None:
        registry = Registry()
        counter = registry.counter("requests_total", "Запросы", ("status",))
        counter.add({"status": "200"}, 2)
        counter.add({"status": "200"}, 1)
        gauge = registry.gauge("up", "Жив", ())
        gauge.set(None, 1)
        histogram = registry.histogram("seconds", "Время", ("path",), (1, 2))
        histogram.observe({"path": "/a"}, 0.5)
        histogram.observe({"path": "/a"}, 3)
        text = registry.render()
        self.assertIn("# HELP requests_total Запросы\n# TYPE requests_total counter\nrequests_total{status=\"200\"} 3", text)
        self.assertEqual(line(text, "up "), "up 1")
        self.assertEqual(line(text, 'seconds_bucket{path="/a",le="1"}'), 'seconds_bucket{path="/a",le="1"} 1')
        self.assertEqual(line(text, 'seconds_bucket{path="/a",le="2"}'), 'seconds_bucket{path="/a",le="2"} 1')
        self.assertEqual(line(text, 'seconds_count{path="/a"}'), 'seconds_count{path="/a"} 2')
        self.assertEqual(line(text, 'seconds_sum{path="/a"}'), 'seconds_sum{path="/a"} 3.5')
        self.assertIn("# TYPE seconds histogram", text)
        self.assertIn("# TYPE up gauge", text)

    def test_labels_are_escaped_and_must_match(self) -> None:
        registry = Registry()
        registry.counter("c", "", ("label",)).add({"label": 'a"b\\c'}, 1)
        self.assertEqual(registry.render().splitlines()[-1], 'c{label="a\\"b\\\\c"} 1')
        with self.assertRaises(ValueError):
            Counter("x", ("a",)).add({"b": "1"}, 1)
        with self.assertRaises(ValueError):
            Gauge("x", ()).set({"a": "1"}, 1)
        with self.assertRaises(ValueError):
            Histogram("x", ("a",), (1,)).observe({}, 1)


class PricingTest(unittest.TestCase):
    def test_known_models_and_unknown_ones(self) -> None:
        rates.cache_clear()
        self.assertEqual(cost_rub("GigaChat", 1_000_000), 65.0)
        self.assertEqual(cost_rub("GigaChat-Max", 2_000_000), 1300.0)
        self.assertEqual(cost_rub("GigaChat-2-Pro", 1_000_000), 500.0)
        self.assertEqual(cost_rub("qwen2.5:7b", 1_000_000), 0.0)  # локальная модель бесплатна
        self.assertEqual(cost_rub("какая-то модель", 1_000_000), 0.0)


class MetricsTest(unittest.TestCase):
    def test_model_call_touches_all_the_right_series(self) -> None:
        item = Metrics()
        item.current_path = "/api/chat"
        call = item.record_model("gigachat", "GigaChat", {"prompt_tokens": 1000, "completion_tokens": 200,
                                                          "precached_prompt_tokens": 300}, 1.5, "ok")
        item.record_model("gigachat", "GigaChat", None, 0.5, "error", path="/api/ask")
        item.record_model("ollama", "qwen2.5:7b", {"prompt_tokens": 10, "completion_tokens": 5}, 2.0, "ok", path="/api/ask")
        item.tool("create_note", "pending")
        item.retry("write_step")
        item.http("/api/chat", "POST", 200, 1.7)
        item.component("local", True)
        item.balance("GigaChat", 245_000_000)
        text = item.render()
        expected = {
            'llm_requests_total{provider="gigachat",model="GigaChat",outcome="ok"}': 'llm_requests_total{provider="gigachat",model="GigaChat",outcome="ok"} 1',
            'llm_requests_total{provider="gigachat",model="GigaChat",outcome="error"}': 'llm_requests_total{provider="gigachat",model="GigaChat",outcome="error"} 1',
            'llm_tokens_total{model="GigaChat",direction="prompt"}': 'llm_tokens_total{model="GigaChat",direction="prompt"} 1000',
            'llm_tokens_total{model="GigaChat",direction="cached"}': 'llm_tokens_total{model="GigaChat",direction="cached"} 300',
            'llm_cost_rubles_total{model="GigaChat"}': 'llm_cost_rubles_total{model="GigaChat"} 0.078',
            'llm_requests_total{provider="ollama",model="qwen2.5:7b",outcome="ok"}': 'llm_requests_total{provider="ollama",model="qwen2.5:7b",outcome="ok"} 1',
            'agent_tool_calls_total{tool="create_note",outcome="pending"}': 'agent_tool_calls_total{tool="create_note",outcome="pending"} 1',
            'agent_retries_total{kind="write_step"}': 'agent_retries_total{kind="write_step"} 1',
            'http_requests_total{path="/api/chat",method="POST",status="200"}': 'http_requests_total{path="/api/chat",method="POST",status="200"} 1',
            'component_up{component="local"}': 'component_up{component="local"} 1',
            'gigachat_balance_tokens{model="GigaChat"}': 'gigachat_balance_tokens{model="GigaChat"} 245000000',
        }
        for prefix, want in expected.items():
            self.assertEqual(line(text, prefix), want)
        # Журнал обращений: путь берётся из текущего запроса потока, если не задан явно; ошибка без usage не стоит денег.
        self.assertEqual([(c.path, c.cost_rub, c.outcome) for c in item.recent],
                         [("/api/chat", 0.078, "ok"), ("/api/ask", 0.0, "error"), ("/api/ask", 0.0, "ok")])
        self.assertEqual(call.seconds, 1.5)

    def test_recent_log_is_bounded(self) -> None:
        item = Metrics()
        for _ in range(metrics_module.RECENT_MAX + 10):
            item.record_model("gigachat", "GigaChat", None, 0.1, "ok")
        self.assertEqual(len(item.recent), metrics_module.RECENT_MAX)
        self.assertEqual(item.recent[-1].prompt_tokens, 0)


if __name__ == "__main__":
    unittest.main()
