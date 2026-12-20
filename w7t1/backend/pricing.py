"""Стоимость обращений к GigaChat по тарифу: ставки — из ai_models_prices.json (там же источник и дата сверки).

Локальная модель бесплатна: для неё ставка 0, но токены и время всё равно считаются.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

IMAGE_FILE = Path(__file__).resolve().parent / "data" / "prices.json"  # в образе
# parent, а не parents[2]: в образе файл лежит в /app и двух уровней до корня просто нет.
REPO_FILE = Path(__file__).resolve().parent.parent.parent / "ai_models_prices.json"  # локально, корень репозитория


@lru_cache(maxsize=1)
def rates() -> dict[str, float]:
    """Имя модели → рубли за 1M токенов; пусто, если файл недоступен (стоимость станет нулевой, а не выдуманной)."""
    path = Path(os.environ.get("PRICES_FILE") or (IMAGE_FILE if IMAGE_FILE.exists() else REPO_FILE))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {name: float(item.get("rub_per_1m") or 0)
            for name, item in (data.get("models") or {}).items() if isinstance(item, dict)}


def rub_per_1m(model: str) -> float:
    table = rates()
    if model in table:
        return table[model]
    # В каталоге тарифа есть записи для обоих написаний: GigaChat-Max и GigaChat-2-Max.
    short = model.removeprefix("GigaChat-2-")
    for candidate in (f"GigaChat-2-{short.removeprefix('GigaChat-')}", short):
        if candidate in table:
            return table[candidate]
    return 0.0


def cost_rub(model: str, tokens: int) -> float:
    return rub_per_1m(model) * tokens / 1_000_000
