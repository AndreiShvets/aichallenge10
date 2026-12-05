"""Память задачи: цель и этап, ограничения и уточнённые факты.

Берёт три части из недели 3: состояние задачи (w3t3), инварианты (w3t4) и
уточнённые факты (w3t1). Хранится отдельно от истории диалога, чтобы длинный
диалог не вытеснял цель.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

STAGES = ("planning", "execution", "validation", "done")
NEXT_STAGE = {"planning": "execution", "execution": "validation", "validation": "done"}


class AppError(RuntimeError):
    """Ошибка сценария: повреждённый файл памяти или недопустимый переход этапа."""


@dataclass
class TaskMemory:
    goal: str = ""
    stage: str = "planning"
    constraints: list[str] = field(default_factory=list)
    facts: dict[str, str] = field(default_factory=dict)

    def render(self) -> str:
        """Блок для промпта: цель, этап, ограничения и факты. Пустые части не выводим."""
        lines: list[str] = []
        if self.goal:
            lines.append(f"Цель: {self.goal}")
        lines.append(f"Этап: {self.stage}")
        if self.constraints:
            lines.append("Ограничения:")
            lines.extend(f"- {item}" for item in self.constraints)
        if self.facts:
            lines.append("Уже уточнено:")
            lines.extend(f"- {key}: {value}" for key, value in self.facts.items())
        return "\n".join(lines)


def load_memory(path: Path) -> TaskMemory:
    if not path.is_file():
        return TaskMemory()
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        # Пустая память вместо испорченной молча потеряла бы цель — останавливаемся.
        raise AppError(f"Файл памяти повреждён: {path}: {exc}") from exc
    memory = TaskMemory(
        goal=str(data.get("goal", "")),
        stage=str(data.get("stage", "planning")),
        constraints=[str(item) for item in data.get("constraints", [])],
        facts={str(k): str(v) for k, v in data.get("facts", {}).items()},
    )
    if memory.stage not in STAGES:
        raise AppError(f"Неизвестный этап в памяти: {memory.stage}")
    return memory


def save_memory(path: Path, memory: TaskMemory) -> None:
    path.write_text(json.dumps(asdict(memory), ensure_ascii=False, indent=2), encoding="utf-8")


def advance_stage(memory: TaskMemory) -> str:
    """Переход к следующему этапу. Из done переходить некуда."""
    if memory.stage not in NEXT_STAGE:
        raise AppError("Задача уже завершена, переходить некуда.")
    memory.stage = NEXT_STAGE[memory.stage]
    return memory.stage
