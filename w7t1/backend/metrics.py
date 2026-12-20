"""Метрики для Prometheus на стандартной библиотеке: счётчики, датчики, гистограммы, текстовый формат.

Почему без prometheus_client: в проекте правило «только стандартная библиотека», а нужно немного —
счётчики с метками и пара гистограмм. Формат экспозиции 0.0.4 Prometheus читает без библиотек.
Здесь же — короткий журнал последних обращений к моделям: агрегаты Prometheus не помнят,
какой именно запрос был самым дорогим, а вопрос «покажи самые дорогие» требует конкретики.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pricing import cost_rub

RECENT_MAX = 1000
LLM_BUCKETS = (0.5, 1, 2, 3, 5, 8, 12, 20, 30, 60, 120)
HTTP_BUCKETS = (0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 300)


def _escape(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _number(value: float) -> str:
    if value != value:  # NaN
        return "NaN"
    if value in (float("inf"), float("-inf")):
        return "+Inf" if value > 0 else "-Inf"
    return repr(float(value)) if not float(value).is_integer() else str(int(value))


class _Labelled:
    """Серии по наборам меток: у каждой метрики фиксированный список имён меток."""

    def __init__(self, name: str, label_names: tuple[str, ...]) -> None:
        self.name = name
        self.label_names = label_names
        self._values: dict[tuple[str, ...], float] = {}

    def _key(self, labels: dict[str, Any] | None) -> tuple[str, ...]:
        labels = labels or {}
        if set(labels) != set(self.label_names):
            raise ValueError(f"{self.name}: метки {sorted(labels)} вместо {sorted(self.label_names)}")
        return tuple(str(labels[name]) for name in self.label_names)

    def _line(self, suffix: str, labels: tuple[str, ...], value: float) -> str:
        pairs = ",".join(f'{name}="{_escape(item)}"' for name, item in zip(self.label_names, labels, strict=True))
        braces = "{" + pairs + "}" if pairs else ""
        return f"{self.name}{suffix}{braces} {_number(value)}"


class Counter(_Labelled):
    def add(self, labels: dict[str, Any] | None, value: float) -> None:
        key = self._key(labels)
        self._values[key] = self._values.get(key, 0.0) + value

    def render(self) -> list[str]:
        return [self._line("", key, value) for key, value in sorted(self._values.items())]


class Gauge(_Labelled):
    def set(self, labels: dict[str, Any] | None, value: float) -> None:
        self._values[self._key(labels)] = float(value)

    def render(self) -> list[str]:
        return [self._line("", key, value) for key, value in sorted(self._values.items())]


class Histogram(_Labelled):
    def __init__(self, name: str, label_names: tuple[str, ...], buckets: tuple[float, ...]) -> None:
        super().__init__(name, label_names)
        self.buckets = buckets
        self._counts: dict[tuple[str, ...], list[float]] = {}
        self._sums: dict[tuple[str, ...], float] = {}
        self._totals: dict[tuple[str, ...], float] = {}  # наблюдения больше последней границы не попадают ни в один bucket

    def observe(self, labels: dict[str, Any] | None, value: float) -> None:
        key = self._key(labels)
        counts = self._counts.setdefault(key, [0.0] * len(self.buckets))
        for index, bound in enumerate(self.buckets):
            if value <= bound:
                counts[index] += 1
        self._sums[key] = self._sums.get(key, 0.0) + value
        self._totals[key] = self._totals.get(key, 0.0) + 1

    def render(self) -> list[str]:
        lines = []
        for key in sorted(self._counts):
            counts = self._counts[key]
            pairs = ",".join(f'{name}="{_escape(item)}"' for name, item in zip(self.label_names, key, strict=True))
            braces = "{" + pairs + "}" if pairs else ""
            for index, bound in enumerate(self.buckets):
                lines.append(f'{self.name}_bucket{{{(pairs + "," if pairs else "")}le="{bound:g}"}} {_number(counts[index])}')
            lines.append(f'{self.name}_bucket{{{(pairs + "," if pairs else "")}le="+Inf"}} {_number(self._totals[key])}')
            lines.append(f"{self.name}_sum{braces} {_number(self._sums[key])}")
            lines.append(f"{self.name}_count{braces} {_number(self._totals[key])}")
        return lines


class Registry:
    """Метрики по имени: создаются один раз, потокобезопасно обновляются, рендерятся в текст."""

    def __init__(self) -> None:
        self._metrics: dict[str, tuple[str, str, Counter | Gauge | Histogram]] = {}
        self._lock = threading.Lock()

    def _get(self, kind: type, name: str, help_text: str, label_names: tuple[str, ...],
             buckets: tuple[float, ...] = ()) -> Any:
        with self._lock:
            if name not in self._metrics:
                metric = (Histogram(name, label_names, buckets) if kind is Histogram
                          else kind(name, label_names))
                type_name = {Counter: "counter", Gauge: "gauge", Histogram: "histogram"}[kind]
                self._metrics[name] = (help_text, type_name, metric)
            return self._metrics[name][2]

    def counter(self, name: str, help_text: str, label_names: tuple[str, ...] = ()) -> Counter:
        return self._get(Counter, name, help_text, label_names)

    def gauge(self, name: str, help_text: str, label_names: tuple[str, ...] = ()) -> Gauge:
        return self._get(Gauge, name, help_text, label_names)

    def histogram(self, name: str, help_text: str, label_names: tuple[str, ...], buckets: tuple[float, ...]) -> Histogram:
        return self._get(Histogram, name, help_text, label_names, buckets)

    def render(self) -> str:
        with self._lock:
            blocks = []
            for name, (help_text, type_name, metric) in self._metrics.items():
                lines = metric.render()
                if lines:
                    blocks.append(f"# HELP {name} {help_text}\n# TYPE {name} {type_name}\n" + "\n".join(lines))
            return "\n".join(blocks) + "\n"


@dataclass(frozen=True)
class ModelCall:
    """Одно обращение к модели: что ушло, что вернулось, сколько стоило и длилось."""

    ts: float
    path: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cost_rub: float
    seconds: float
    outcome: str


class Metrics:
    """Все метрики сервиса и журнал последних обращений к моделям."""

    def __init__(self) -> None:
        self.registry = Registry()
        self.recent: deque[ModelCall] = deque(maxlen=RECENT_MAX)
        self._local = threading.local()
        # Дневной бюджет подписывается здесь: каждое обращение к модели докладывает свой расход.
        self.on_model_call: Callable[[str, int], None] | None = None

    # --- обращение к модели --------------------------------------------------------

    @property
    def current_path(self) -> str:
        """Эндпоинт, в рамках которого идёт обращение к модели (для журнала и меток пути)."""
        return getattr(self._local, "path", "")

    @current_path.setter
    def current_path(self, path: str) -> None:
        self._local.path = path

    def record_model(self, provider: str, model: str, usage: dict[str, Any] | None, seconds: float,
                     outcome: str, path: str = "") -> ModelCall:
        usage = usage or {}
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        cached = int(usage.get("cached_prompt_tokens") or usage.get("precached_prompt_tokens") or 0)
        call = ModelCall(time.time(), path or self.current_path or "internal", provider, model,
                         prompt, completion, cached, cost_rub(model, prompt + completion), seconds, outcome)
        self.registry.counter("llm_requests_total", "Обращения к моделям", ("provider", "model", "outcome")).add(
            {"provider": provider, "model": model, "outcome": outcome}, 1)
        if usage:
            tokens = self.registry.counter("llm_tokens_total", "Токены по моделям", ("model", "direction"))
            tokens.add({"model": model, "direction": "prompt"}, prompt)
            tokens.add({"model": model, "direction": "completion"}, completion)
            tokens.add({"model": model, "direction": "cached"}, cached)
            self.registry.counter("llm_cost_rubles_total", "Стоимость обращений по тарифу, рубли (оценка)", ("model",)).add(
                {"model": model}, call.cost_rub)
        self.registry.histogram("llm_request_duration_seconds", "Время ответа модели", ("model",), LLM_BUCKETS).observe(
            {"model": model}, seconds)
        self.recent.append(call)
        if self.on_model_call is not None:
            self.on_model_call(model, prompt + completion)
        return call

    # --- кэш и лимиты --------------------------------------------------------------------------

    def cache(self, kind: str, hit: bool) -> None:
        self.registry.counter("cache_lookups_total", "Обращения к кэшу ответов", ("kind", "result")).add(
            {"kind": kind, "result": "hit" if hit else "miss"}, 1)

    def rejected(self, reason: str) -> None:
        self.registry.counter("requests_rejected_total", "Запросы, отклонённые лимитами или очередью", ("reason",)).add(
            {"reason": reason}, 1)

    # --- агент ----------------------------------------------------------------------

    def tool(self, name: str, outcome: str) -> None:
        self.registry.counter("agent_tool_calls_total", "Вызовы инструментов агента", ("tool", "outcome")).add(
            {"tool": name, "outcome": outcome}, 1)

    def retry(self, kind: str) -> None:
        self.registry.counter("agent_retries_total", "Повторные обращения: замечания модели, шаг записи, повтор вызова", ("kind",)).add(
            {"kind": kind}, 1)

    # --- HTTP -----------------------------------------------------------------------

    def http(self, path: str, method: str, status: int, seconds: float) -> None:
        labels = {"path": path, "method": method, "status": str(status)}
        self.registry.counter("http_requests_total", "HTTP-запросы", ("path", "method", "status")).add(labels, 1)
        self.registry.histogram("http_request_duration_seconds", "Время HTTP-запроса", ("path",), HTTP_BUCKETS).observe(
            {"path": path}, seconds)

    # --- состояние ------------------------------------------------------------------

    def component(self, component: str, ok: bool) -> None:
        self.registry.gauge("component_up", "Компонент доступен (1) или нет (0)", ("component",)).set(
            {"component": component}, 1.0 if ok else 0.0)

    def balance(self, model: str, tokens: float) -> None:
        self.registry.gauge("gigachat_balance_tokens", "Остаток пакета токенов GigaChat", ("model",)).set(
            {"model": model}, tokens)

    def render(self) -> str:
        return self.registry.render()


METRICS = Metrics()
