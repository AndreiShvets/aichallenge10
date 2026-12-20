"""Планировщик наблюдателя: предупреждения каждые несколько минут, сводка раз в сутки, остаток пакетов в метриках.

Обычный поток со сном: cron на хосте не нужен, всё живёт в процессе сервиса и гаснет вместе с ним.
Один инцидент — одно письмо: пока набор проблем не изменится, повторов нет; если проблема держится
дольше шести часов, напоминание уходит снова.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from config import Settings
from mailer import MailError, Mailer
from metrics import METRICS
from observer import Observer, find_problems
from prometheus import Prometheus, PrometheusError

REMIND_AFTER = 6 * 3600.0
BALANCE_REFRESH = 6 * 3600.0
DAILY_SUBJECT = "Ассистент по курсу — сводка за сутки"
ALERT_SUBJECT = "Ассистент по курсу — требует внимания"


class Scheduler:
    def __init__(self, settings: Settings, prometheus: Prometheus, observer: Observer, mailer: Mailer,
                 refresh_balance: Callable[[], dict[str, float]] | None = None, quiet: bool = False,
                 health: Callable[[], Any] | None = None) -> None:
        self.settings = settings
        self.prometheus = prometheus
        self.observer = observer
        self.mailer = mailer
        self.refresh_balance = refresh_balance
        self.quiet = quiet
        self.health = health  # обновляет датчики component_up: без опроса здоровья они бы застревали на старом значении
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.alerted: tuple[str, ...] | None = None
        self.alerted_at = 0.0
        self.last_report_day = ""
        self.balance: dict[str, float] = {}
        self.balance_fetched_at = 0.0

    # --- расписание -----------------------------------------------------------------

    def start(self, report_on_start: bool = False) -> None:
        if report_on_start:
            # Сводка сразу после старта: метрикам нужно несколько секунд, чтобы появиться в Prometheus.
            threading.Thread(target=lambda: (time.sleep(15), self.run_once(force_report=True)), daemon=True).start()
        self._thread = threading.Thread(target=self._loop, name="observer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _loop(self) -> None:
        while not self._stop.wait(self.settings.alert_check_minutes * 60):
            try:
                self.run_once()
            except Exception as exc:  # noqa: BLE001 — поток не должен падать молча
                self._log("scheduler_error", error=str(exc)[:200])

    def _log(self, event: str, **fields: object) -> None:
        if not self.quiet:
            record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event, **fields}
            print(record, flush=True)

    # --- один проход: метрики баланса, предупреждения, сводка ---------------------------------------

    def update_balance(self, now: float) -> None:
        """Остаток пакетов — датчик в Prometheus: из API раз в шесть часов, в промежутке — кэш, чтобы серия не устарела."""
        if self.refresh_balance is not None and now - self.balance_fetched_at >= BALANCE_REFRESH:
            try:
                self.balance = {model: float(value) for model, value in self.refresh_balance().items()}
                self.balance_fetched_at = now
            except Exception as exc:  # noqa: BLE001 — остаток пакетов не должен ронять наблюдателя
                self._log("balance_error", error=str(exc)[:200])
        for model, value in self.balance.items():
            METRICS.balance(model, value)

    def run_once(self, now: float | None = None, force_report: bool = False) -> list[str]:
        """Возвращает темы отправленных писем; параметр времени — для тестов."""
        now = time.time() if now is None else now
        sent: list[str] = []
        self.update_balance(now)
        health: dict[str, Any] | None = None
        if self.health is not None:
            try:
                health = self.health()
            except Exception as exc:  # noqa: BLE001 — проверка здоровья не должна ронять наблюдателя
                self._log("health_error", error=str(exc)[:200])
        # Компоненты — из свежего health(): датчик в Prometheus обновится только следующим сбором.
        components = None
        if isinstance(health, dict):
            # index в health() — это {"chunks": N}, остальные компоненты — {"ok": bool}
            components = {"index": bool(health.get("index", {}).get("chunks")),
                          **{name: bool(health.get(name, {}).get("ok")) for name in ("local", "embedder", "cloud")}}
        problems = find_problems(self.prometheus, self.settings.alert_error_ratio,
                                 self.settings.token_budget_hour, self.settings.balance_min_tokens, components)
        signature = tuple(problems)
        if problems and (signature != self.alerted or now - self.alerted_at >= REMIND_AFTER):
            try:
                text = self.observer.alert_text(problems, self.prometheus)
                self.mailer.send(ALERT_SUBJECT, text)
                sent.append(ALERT_SUBJECT)
                self.alerted, self.alerted_at = signature, now
                self._log("alert_sent", problems=problems)
            except (MailError, PrometheusError) as exc:
                self._log("alert_failed", error=str(exc)[:200])
        elif not problems and self.alerted is not None:
            self.alerted = None
            self._log("alert_resolved")
        if force_report or self._is_report_time(now):
            try:
                text, _ = self.observer.daily_report(self.prometheus)
                self.mailer.send(DAILY_SUBJECT, text)
                sent.append(DAILY_SUBJECT)
                self.last_report_day = self._local_day(now)
                self._log("report_sent")
            except (MailError, PrometheusError) as exc:
                self._log("report_failed", error=str(exc)[:200])
        return sent

    def _local(self, now: float) -> datetime:
        return datetime.fromtimestamp(now, tz=timezone(timedelta(hours=self.settings.report_tz_offset)))

    def _local_day(self, now: float) -> str:
        return self._local(now).strftime("%Y-%m-%d")

    def _is_report_time(self, now: float) -> bool:
        local = self._local(now)
        return local.strftime("%H:%M") >= self.settings.report_time and self.last_report_day != self._local_day(now)
