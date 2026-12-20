"""Агент-наблюдатель: инструменты с фиксированными запросами к Prometheus, сводка и проверка порогов.

Модель не пишет сырой PromQL — она выбирает инструмент и период, а запросы и их границы заданы здесь.
Так ответ о состоянии сервиса опирается на числа из мониторинга, а не на догадки модели.
Агрегаты Prometheus не помнят, какой именно запрос был самым дорогим: для этого журнал последних
обращений к моделям из metrics.py.
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from llm import Backend, LlmError, complete
from metrics import METRICS
from prometheus import Prometheus, PrometheusError
from tools import Tool, ToolContext, ToolError, ToolResult

PERIOD = re.compile(r"^(\d+)([smhdw])$")
PERIOD_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
PERIOD_PROPERTY = {"type": "string", "description": "Период: число с единицей s, m, h, d или w, например 15m, 1h, 24h, 7d"}
MAX_TOP = 20
ALERT_WINDOW = "10m"
LOCAL_HOURS = 3  # московское время в письмах и ответах


def _now() -> datetime:
    return datetime.now(timezone(timedelta(hours=LOCAL_HOURS)))


def _period(args: dict[str, Any], default: str = "1h") -> str:
    raw = str(args.get("period") or default).strip()
    if not PERIOD.match(raw):
        raise ToolError("Период — число с единицей s, m, h, d или w, например 1h или 24h")
    return raw


def _seconds(period: str) -> int:
    match = PERIOD.match(period or "")
    return int(match.group(1)) * PERIOD_SECONDS[match.group(2)] if match else 0


def _client(ctx: ToolContext) -> Prometheus:
    if ctx.prometheus is None:
        raise ToolError("Мониторинг не настроен: у агента нет адреса Prometheus")
    return ctx.prometheus


def _pairs(prom: Prometheus, promql: str, labels: tuple[str, str]) -> dict[str, float]:
    """Суммы по двум меткам: {'GigaChat|prompt': 10.0}."""
    result: dict[str, float] = {}
    for item in prom.query(promql):
        metric = item.get("metric") or {}
        try:
            result["|".join(str(metric.get(name, "")) for name in labels)] = float(item["value"][1])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise PrometheusError(f"неожиданный ответ Prometheus: {item}") from exc
    return result


def _round(value: float, digits: int = 2) -> float:
    # histogram_quantile без данных отдаёт NaN; NaN — не JSON, и GigaChat отклоняет результат функции (422).
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        return 0.0
    return round(value, digits)


def _count(value: float) -> int:
    """Счётчик за период: increase() экстраполирует и отдаёт дроби, а запросы и токены целые.

    Маленькие значения не округляются до нуля: один вызов за сутки — это 1, а не 0.
    """
    value = _round(value)
    return 0 if value <= 0 else max(1, round(value))


def snapshot(prom: Prometheus, period: str) -> dict[str, Any]:
    """Все ключевые числа за период одним словарём — основа сводки и ответов агента."""
    window = f"[{period}]"
    by_status = prom.table(f"sum by (status) (increase(http_requests_total{window}))", "status")
    total = sum(by_status.values())
    errors = sum(value for status, value in by_status.items() if status.startswith("5"))
    return {
        "period": period,
        "units": "время в секундах; стоимость в рублях (оценка по тарифу); p95 — 95 % обращений быстрее этого времени; "
                  "ошибка_5xx — доля ответов с кодом 5xx",
        "http": {
            "total": _count(total),
            "errors_5xx": _count(errors),
            "error_ratio": _round(errors / total, 4) if total else 0.0,
            "by_status": {key: _count(value) for key, value in sorted(by_status.items())},
            "p95_seconds": _round(prom.scalar(
                f"histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{window})))"), 3),
        },
        "models": {
            "calls_ok": {k: _count(v) for k, v in prom.table(f'sum by (model) (increase(llm_requests_total{{outcome="ok"}}{window}))', "model").items()},
            "calls_error": {k: _count(v) for k, v in prom.table(f'sum by (model) (increase(llm_requests_total{{outcome="error"}}{window}))', "model").items()},
            "tokens": {k: _count(v) for k, v in _pairs(prom, f"sum by (model, direction) (increase(llm_tokens_total{window}))", ("model", "direction")).items()},
            "cost_rub_by_model": {k: _round(v) for k, v in prom.table(f"sum by (model) (increase(llm_cost_rubles_total{window}))", "model").items()},
            "p95_seconds": _round(prom.scalar(
                f"histogram_quantile(0.95, sum by (le) (rate(llm_request_duration_seconds_bucket{window})))"), 3),
        },
        "tools": {k: _count(v) for k, v in _pairs(prom, f"sum by (tool, outcome) (increase(agent_tool_calls_total{window}))", ("tool", "outcome")).items()},
        "retries": {k: _count(v) for k, v in prom.table(f"sum by (kind) (increase(agent_retries_total{window}))", "kind").items()},
        # Слова вместо 0/1: модель читала нули как «всё работает».
        "components": {name: "ok" if value >= 1 else "недоступен" for name, value in prom.table("component_up", "component").items()},
        "balance_tokens": prom.table("gigachat_balance_tokens", "model"),
    }


def attention(data: dict[str, Any]) -> list[str]:
    """Что в снимке требует внимания: готовые фразы, чтобы модель не пропустила проблему."""
    items = [f"компонент {name} недоступен" for name, state in data["components"].items() if state != "ok"]
    http = data["http"]
    if http["total"] >= 5 and http["error_ratio"] >= 0.1:
        items.append(f"доля ошибок 5xx — {http['error_ratio']:.0%} ({http['errors_5xx']} из {http['total']})")
    for model, count in data["models"]["calls_error"].items():
        if count >= 3:
            items.append(f"модель {model}: ошибок за период — {count}")
    return items


def _service_summary(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    period = _period(args)
    data = snapshot(_client(ctx), period)
    data["attention"] = attention(data)
    summary = f"сводка за {period}: запросов {data['http']['total']}, ошибок 5xx {data['http']['errors_5xx']}"
    if data["attention"]:
        summary += "; требует внимания: " + "; ".join(data["attention"])
    return ToolResult(True, summary, data)


def _top_requests(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    period = _period(args, "24h")
    by = str(args.get("by") or "cost").strip().lower()
    if by not in ("cost", "duration", "tokens"):
        raise ToolError("Аргумент by: cost, duration или tokens")
    try:
        limit = max(1, min(int(args.get("limit") or 5), MAX_TOP))
    except (TypeError, ValueError) as exc:
        raise ToolError("Аргумент limit — целое число") from exc
    since = time.time() - _seconds(period)
    key = {"cost": lambda c: c.cost_rub, "duration": lambda c: c.seconds,
           "tokens": lambda c: c.prompt_tokens + c.completion_tokens}[by]
    calls = sorted((c for c in METRICS.recent if c.ts >= since), key=key, reverse=True)[:limit]
    items = [{"time": datetime.fromtimestamp(c.ts, tz=timezone(timedelta(hours=LOCAL_HOURS))).strftime("%d.%m %H:%M:%S"),
              "path": c.path, "model": c.model, "prompt_tokens": c.prompt_tokens,
              "completion_tokens": c.completion_tokens, "cost_rub": _round(c.cost_rub, 4),
              "seconds": _round(c.seconds, 2), "outcome": c.outcome} for c in calls]
    title = {"cost": "дорогие", "duration": "медленные", "tokens": "прожорливые"}[by]
    return ToolResult(True, f"самые {title} обращения за {period}: {len(items)}", {"by": by, "period": period, "requests": items})


def _error_rate(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    period = _period(args)
    prom = _client(ctx)
    window = f"[{period}]"
    data = {
        "period": period,
        "errors_5xx_by_path": {k: _count(v) for k, v in prom.table(f'sum by (path) (increase(http_requests_total{{status=~"5.."}}{window}))', "path").items() if v > 0},
        "requests_by_path": {k: _count(v) for k, v in prom.table(f"sum by (path) (increase(http_requests_total{window}))", "path").items()},
        "model_errors": {k: _count(v) for k, v in prom.table(f'sum by (model) (increase(llm_requests_total{{outcome="error"}}{window}))', "model").items() if v > 0},
        "tool_errors": {k: _count(v) for k, v in _pairs(prom, f'sum by (tool, outcome) (increase(agent_tool_calls_total{{outcome!="pending"}}{window}))', ("tool", "outcome")).items() if v > 0},
        "retries": {k: _count(v) for k, v in prom.table(f"sum by (kind) (increase(agent_retries_total{window}))", "kind").items() if v > 0},
    }
    return ToolResult(True, f"ошибки за {period}", data)


def _tool_usage(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    period = _period(args)
    window = f"[{period}]"
    usage = _pairs(_client(ctx), f"sum by (tool, outcome) (increase(agent_tool_calls_total{window}))", ("tool", "outcome"))
    total = sum(usage.values())
    return ToolResult(True, f"вызовов инструментов за {period}: {_count(total)}",
                      {"period": period, "total": _count(total), "by_tool": {k: _count(v) for k, v in usage.items()}})


def _budget_status(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    prom = _client(ctx)
    data = {"balance_tokens": prom.table("gigachat_balance_tokens", "model")}
    for period in ("24h", "7d"):
        window = f"[{period}]"
        data[f"tokens_{period}"] = {k: _count(v) for k, v in prom.table(f"sum by (model) (increase(llm_tokens_total{window}))", "model").items()}
        data[f"cost_rub_{period}"] = _round(prom.scalar(f"sum(increase(llm_cost_rubles_total{window}))"))
    balance = sum(data["balance_tokens"].values())
    return ToolResult(True, f"баланс GigaChat: {balance:,.0f} токенов; расход за 24 ч: {sum(data['tokens_24h'].values()):,.0f}".replace(",", " "), data)


OBSERVER_TOOLS: list[Tool] = [
    Tool("service_summary", "Сводка по сервису за период: запросы и ошибки HTTP, обращения к моделям, токены, стоимость, p95 времени, компоненты, остаток пакетов.",
         {"type": "object", "properties": {"period": PERIOD_PROPERTY}}, _service_summary),
    Tool("top_requests", "Самые дорогие, самые медленные или самые «прожорливые» по токенам обращения к моделям за период: путь, модель, токены, стоимость, время, исход.",
         {"type": "object", "properties": {"by": {"type": "string", "description": "cost | duration | tokens"},
                                           "period": PERIOD_PROPERTY,
                                           "limit": {"type": "integer", "description": "Сколько записей, не больше 20"}},
          "required": ["by"]}, _top_requests),
    Tool("error_rate", "Ошибки за период: 5xx по эндпоинтам, ошибки моделей, ошибки инструментов и повторные обращения по видам.",
         {"type": "object", "properties": {"period": PERIOD_PROPERTY}}, _error_rate),
    Tool("tool_usage", "Сколько раз какие инструменты агента вызывались за период и с каким исходом.",
         {"type": "object", "properties": {"period": PERIOD_PROPERTY}}, _tool_usage),
    Tool("budget_status", "Бюджет GigaChat: остаток пакетов по моделям, расход токенов и стоимость за 24 часа и 7 дней.", {"type": "object", "properties": {}}, _budget_status),
]


# --- сводки и предупреждения ------------------------------------------------------------------------


def _fmt(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def format_report(data: dict[str, Any], local_now: str, previous: dict[str, Any] | None = None) -> str:
    """Текст сводки по снимку: числа в читаемом виде, без интерпретаций — их добавляет модель."""
    http, models = data["http"], data["models"]
    lines = [f"Сводка «Ассистент по курсу» за {data['period']} (на {local_now})",
             f"HTTP: запросов {_fmt(http['total'])}, ошибок 5xx — {_fmt(http['errors_5xx'])} ({http['error_ratio']:.1%}); "
             f"модели: p95 времени {models['p95_seconds']} с"]
    for model in sorted(set(models["calls_ok"]) | set(models["calls_error"])):
        ok, err = models["calls_ok"].get(model, 0), models["calls_error"].get(model, 0)
        tokens = {key.split("|")[1]: value for key, value in models["tokens"].items() if key.startswith(model + "|")}
        cost = models["cost_rub_by_model"].get(model, 0)
        lines.append(f"  {model}: обращений {_fmt(ok + err)} (ошибок {_fmt(err)}), токенов "
                     f"{_fmt(sum(tokens.values()))} (prompt {_fmt(tokens.get('prompt', 0))}, completion {_fmt(tokens.get('completion', 0))}), "
                     f"стоимость {cost:.2f} ₽")
    if data["tools"]:
        by_tool: dict[str, dict[str, float]] = {}
        for key, value in data["tools"].items():
            tool, outcome = key.split("|", 1)
            by_tool.setdefault(tool, {})[outcome] = value
        lines.append("Инструменты: " + "; ".join(
            f"{tool} {_fmt(sum(outcomes.values()))} (" + ", ".join(f"{name} {_fmt(value)}" for name, value in sorted(outcomes.items())) + ")"
            for tool, outcomes in sorted(by_tool.items())))
    else:
        lines.append("Инструменты: вызовов не было")
    retries = ", ".join(f"{kind} {_fmt(value)}" for kind, value in sorted(data["retries"].items()) if value > 0)
    lines.append("Повторные обращения: " + (retries or "не было"))
    lines.append("Компоненты: " + ", ".join(f"{name} {state}" for name, state in sorted(data["components"].items())))
    if data["balance_tokens"]:
        lines.append("Баланс GigaChat: " + ", ".join(f"{model} {_fmt(value)}" for model, value in sorted(data["balance_tokens"].items())))
    if previous:
        def signed(value: float) -> str:
            return ("+" if value >= 0 else "−") + _fmt(abs(value))

        tokens_now = sum(models["tokens"].values())
        tokens_before = sum(previous["models"]["tokens"].values())
        cost_now = sum(models["cost_rub_by_model"].values())
        cost_before = sum(previous["models"]["cost_rub_by_model"].values())
        lines.append(f"К прошлой сводке: запросов {signed(http['total'] - previous['http']['total'])}, "
                     f"токенов {signed(tokens_now - tokens_before)}, "
                     f"стоимость {("+" if cost_now - cost_before >= 0 else "−")}{abs(cost_now - cost_before):.2f} ₽")
    return "\n".join(lines)


def find_problems(prom: Prometheus, error_ratio: float, token_budget_hour: int, balance_min_tokens: int,
                  components: dict[str, bool] | None = None) -> list[str]:
    """Пороговые проверки последнего окна: пусто — всё в норме. Тексты идут в письмо как есть.

    components — свежий результат health(), если он есть: датчик в Prometheus обновится только следующим сбором.
    """
    problems: list[str] = []
    window = f"[{ALERT_WINDOW}]"
    try:
        by_status = prom.table(f"sum by (status) (increase(http_requests_total{window}))", "status")
        total = sum(by_status.values())
        errors = sum(value for status, value in by_status.items() if status.startswith("5"))
        # Пять и меньше запросов за окно не считаются: доля на таком объёме — шум.
        if total > 5 and errors / total >= error_ratio:
            problems.append(f"доля ошибок 5xx за {ALERT_WINDOW} — {errors / total:.0%} ({_fmt(errors)} из {_fmt(total)} запросов)")
        states = components if components is not None else {name: value >= 1 for name, value in prom.table("component_up", "component").items()}
        for component, up in states.items():
            if not up:
                problems.append(f"компонент {component} недоступен")
        model_errors = {k: v for k, v in prom.table(f'sum by (model) (increase(llm_requests_total{{outcome="error"}}{window}))', "model").items() if v >= 3}
        for model, value in model_errors.items():
            problems.append(f"модель {model}: {_fmt(value)} ошибок за {ALERT_WINDOW}")
        if token_budget_hour > 0:
            hour = sum(prom.table("sum by (model) (increase(llm_tokens_total[1h]))", "model").values())
            if hour > token_budget_hour:
                problems.append(f"расход токенов за час — {_fmt(hour)} при бюджете {_fmt(token_budget_hour)}")
        if balance_min_tokens > 0:
            for model, value in prom.table("gigachat_balance_tokens", "model").items():
                if 0 < value < balance_min_tokens:
                    problems.append(f"остаток пакета {model} — {_fmt(value)} токенов при пороге {_fmt(balance_min_tokens)}")
    except PrometheusError as exc:
        problems.append(f"мониторинг недоступен: {exc}")
    return problems


class Observer:
    """Сводка за период и текст предупреждения: числа из Prometheus, пара предложений от модели."""

    def __init__(self, backend: Backend | None) -> None:
        self.backend = backend  # None или заглушка — сводка уходит без комментария модели

    def narrate(self, report: str, focus: str) -> str:
        """Короткий комментарий к цифрам; при отказе модели сводка идёт без него."""
        if self.backend is None or self.backend.provider == "stub":
            return ""
        prompt = (f"{focus}\n\n{report}\n\nНапиши 3–5 предложений: что главное в этих цифрах и на что обратить "
                  "внимание. Только факты из данных выше, без домыслов и без повторения всех чисел.")
        try:
            return complete(self.backend, prompt, None).text.strip()
        except LlmError:
            return ""

    def daily_report(self, prom: Prometheus, period: str = "24h") -> tuple[str, dict[str, Any]]:
        data = snapshot(prom, period)
        report = format_report(data, _now().strftime("%d.%m.%Y %H:%M МСК"))
        comment = self.narrate(report, "Ежедневная сводка сервиса.")
        if comment:
            report += "\n\n" + comment
        return report, data

    def alert_text(self, problems: list[str], prom: Prometheus) -> str:
        head = "Требует внимания:\n  - " + "\n  - ".join(problems)
        try:
            report = head + "\n\n" + format_report(snapshot(prom, ALERT_WINDOW), _now().strftime("%d.%m.%Y %H:%M МСК"))
        except PrometheusError:
            # Сам мониторинг недоступен: цифр нет, и предупреждение уходит без них — честно.
            return head
        comment = self.narrate(report, "Предупреждение: в сервисе проблема.")
        return report + ("\n\n" + comment if comment else "")
