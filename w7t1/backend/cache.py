"""Кэш ответов на чтение: одинаковые вопросы разных пользователей не должны платить за модель дважды.

Ключ — нормализованный текст (регистр и пробелы не важны). Хранится в памяти с пределом числа записей
и временем жизни; LRU — чтобы часто задаваемые вопросы оставались, а одиночные вымывались.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from typing import Generic, TypeVar

from verify import normalize

T = TypeVar("T")


def cache_key(*parts: str) -> str:
    """Регистр, пунктуация и пробелы не влияют на ключ: «Какой порт?» и «какой порт» — один вопрос."""
    return "|".join(re.sub(r"[^\w\s]", "", normalize(part)).strip() for part in parts)


class AnswerCache(Generic[T]):
    def __init__(self, max_items: int, ttl: float, enabled: bool = True) -> None:
        self.max_items = max_items
        self.ttl = ttl
        self.enabled = enabled
        self._items: OrderedDict[str, tuple[float, T]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> T | None:
        if not self.enabled:
            return None
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            expires, value = item
            if time.monotonic() > expires:
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return value

    def put(self, key: str, value: T) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        with self._lock:
            self._items[key] = (now + self.ttl, value)
            self._items.move_to_end(key)
            for name in [key_ for key_, (expires, _) in self._items.items() if expires < now]:
                del self._items[name]
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
