"""Тонкий клиент HTTP API Prometheus на urllib: мгновенный запрос и таблица «значение метки → число».

Агент-наблюдатель не пишет сырой PromQL: запросы фиксированы в инструментах observer.py,
а здесь только транспорт и разбор ответа.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class PrometheusError(RuntimeError):
    """Prometheus недоступен или вернул не то, что ждали."""


class Prometheus:
    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def query(self, promql: str) -> list[dict[str, Any]]:
        """Мгновенный запрос: список серий с метками и значением."""
        url = f"{self.base_url}/api/v1/query?" + urllib.parse.urlencode({"query": promql})
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=self.timeout) as response:
                payload = json.loads(response.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise PrometheusError(f"Prometheus недоступен: {str(exc)[:120]}") from exc
        if payload.get("status") != "success":
            raise PrometheusError(f"Prometheus: {str(payload.get('error'))[:160]}")
        result = (payload.get("data") or {}).get("result") or []
        return result if isinstance(result, list) else []

    def scalar(self, promql: str) -> float:
        """Одно число; 0, если серий нет — «нет данных» и «ноль» для счётчика за период одно и то же."""
        series = self.query(promql)
        try:
            return float(series[0]["value"][1]) if series else 0.0
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise PrometheusError(f"неожиданный ответ Prometheus: {series[:1]}") from exc

    def table(self, promql: str, label: str) -> dict[str, float]:
        """Значения по одной метке: {'GigaChat': 123.0}."""
        table: dict[str, float] = {}
        for item in self.query(promql):
            metric = item.get("metric") or {}
            try:
                table[str(metric.get(label, ""))] = float(item["value"][1])
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise PrometheusError(f"неожиданный ответ Prometheus: {item}") from exc
        return table
