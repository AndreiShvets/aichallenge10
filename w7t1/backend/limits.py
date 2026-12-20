"""Лимиты расхода: запросы на устройство в час и дневной бюджет сервиса в токенах.

Проверка идёт в коде до вызова модели: исчерпанный лимит не стоит ни токена, а пользователь получает
понятный текст, а не пустоту. Счётчик токенов питается из metrics.py — каждое обращение к модели
докладывает сюда свой расход.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

HOUR = 3600.0


class Limiter:
    def __init__(self, per_hour: int, daily_tokens: int, tz_offset: int = 3) -> None:
        self.per_hour = per_hour  # 0 — без лимита
        self.daily_tokens = daily_tokens  # 0 — без бюджета
        self.tz_offset = tz_offset
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._day = ""
        self._tokens_today = 0

    # --- запросы на устройство ---------------------------------------------------------------

    def device_wait(self, client_id: str, now: float | None = None) -> float:
        """Сколько секунд ждать до следующего запроса; 0 — можно сразу."""
        if self.per_hour <= 0:
            return 0.0
        now = time.time() if now is None else now
        with self._lock:
            stamps = self._requests[client_id]
            while stamps and now - stamps[0] >= HOUR:
                stamps.popleft()
            if len(stamps) < self.per_hour:
                stamps.append(now)
                if len(self._requests) > 5000:  # устройства, которых давно не было, не храним
                    for key in [k for k, v in self._requests.items() if not v or now - v[-1] >= HOUR]:
                        del self._requests[key]
                return 0.0
            return HOUR - (now - stamps[0])

    # --- дневной бюджет ----------------------------------------------------------------------

    def add_tokens(self, model: str, tokens: int) -> None:
        if self.daily_tokens <= 0 or tokens <= 0:
            return
        with self._lock:
            self._roll_day(time.time())
            self._tokens_today += tokens

    def budget_message(self, now: float | None = None) -> str | None:
        """Текст отказа, если бюджет исчерпан; None — расходывать можно."""
        if self.daily_tokens <= 0:
            return None
        now = time.time() if now is None else now
        with self._lock:
            self._roll_day(now)
            if self._tokens_today < self.daily_tokens:
                return None
            resets = self._local_midnight(now).strftime("%H:%M")
        return (f"Дневной бюджет сервиса исчерпан: {self._tokens_today:,} токенов из {self.daily_tokens:,}. "
                f"Возобновится в {resets} МСК.").replace(",", " ")

    def used_fraction(self, now: float | None = None) -> float:
        if self.daily_tokens <= 0:
            return 0.0
        with self._lock:
            self._roll_day(time.time() if now is None else now)
            return self._tokens_today / self.daily_tokens

    def _roll_day(self, now: float) -> None:
        day = datetime.fromtimestamp(now, tz=timezone(timedelta(hours=self.tz_offset))).strftime("%Y-%m-%d")
        if day != self._day:
            self._day, self._tokens_today = day, 0

    def _local_midnight(self, now: float) -> datetime:
        local = datetime.fromtimestamp(now, tz=timezone(timedelta(hours=self.tz_offset)))
        return (local + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
