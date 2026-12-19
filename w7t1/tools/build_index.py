"""Сборка индекса курса для сервиса: индексатор w5t1, стратегия structure, выход — w7t1/index.

    python3 w7t1/tools/build_index.py

Корпус — тот же, что в w5t1 (все README задач, корневые README и AGENTS.md, код w4t5),
поэтому README новых задач попадают в индекс сами. Индекс w5t1/index не трогается:
на нём воспроизводятся результаты недель 5–6. Эмбеддинги — локальный Ollama, nomic-embed-text.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "w5t1"))

from chunking import STRATEGY_STRUCTURE, chunk_structure  # noqa: E402
from corpus import load_corpus  # noqa: E402
from index import build_index, save_index  # noqa: E402
from ollama_client import OllamaClient  # noqa: E402

OUT_DIR = HERE.parent / "index"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    documents = load_corpus()
    chunks = [chunk for document in documents for chunk in chunk_structure(document)]
    print(f"Корпус: {len(documents)} документов, {sum(len(document.text) for document in documents)} символов")
    per_folder = Counter(chunk.source.split("/")[0] for chunk in chunks)
    print("Чанков по папкам:", ", ".join(f"{folder} — {count}" for folder, count in sorted(per_folder.items())))
    index = build_index(chunks, STRATEGY_STRUCTURE, OllamaClient())
    path = save_index(index, OUT_DIR)
    print(f"{STRATEGY_STRUCTURE}: {len(chunks)} чанков, {len(index.entries[0].vector)} измерений → {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
