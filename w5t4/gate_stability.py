"""Повторные вызовы гейта релевантности на тех же примерах — замер нестабильности.

Один и тот же вопрос с теми же фрагментами отправляется несколько раз. Если вердикт
меняется между повторами, гейт недетерминирован, и одиночный прогон ничего не доказывает.

Запуск:
  python3 gate_stability.py              # 15 примеров × 3 повтора
  python3 gate_stability.py --repeat 5   # больше повторов
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from gigachat_client import DEFAULT_SCOPE, GigaChatClient, TOKEN_CACHE_FILE, default_ca_cert_files
from main import CONFIG_NAME, PROJECT_DIR, QUESTIONS_FILE, TRAPS_FILE, STRATEGY, _credentials, load_questions
from ollama_client import OllamaClient
from pipeline import CONFIGS, retrieve
from relevance import RELEVANCE_VARIANT, is_relevant
from retrieval import Bm25Index, load_chunks

RESULTS_DIR = PROJECT_DIR / "results"
DEFAULT_REPEAT = 3


def parse_args(argv: list[str]) -> int:
    repeat = DEFAULT_REPEAT
    index = 0
    while index < len(argv):
        name, sep, value = argv[index].partition("=")
        if name != "--repeat":
            raise SystemExit(f"Неизвестный аргумент {name}. Доступен: --repeat.")
        if not sep:
            index += 1
            value = argv[index]
        repeat = int(value)
        index += 1
    return repeat


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    repeat = parse_args(sys.argv[1:])
    model = os.environ.get("GIGACHAT_MODEL", "").strip() or "GigaChat"
    chunks = load_chunks(STRATEGY)
    bm25 = Bm25Index(chunks)
    ollama = OllamaClient()
    config = next(item for item in CONFIGS if item.name == CONFIG_NAME)
    client = GigaChatClient(
        credentials=_credentials(),
        scope=os.environ.get("GIGACHAT_SCOPE", "").strip() or DEFAULT_SCOPE,
        ca_cert_files=default_ca_cert_files(),
        token_cache_file=TOKEN_CACHE_FILE,
    )
    token = client.get_access_token()
    examples = [("question", q) for q in load_questions(QUESTIONS_FILE)]
    examples += [("trap", t) for t in load_questions(TRAPS_FILE)]
    rows: list[dict[str, Any]] = []
    tokens = 0
    for kind, question in examples:
        context = [hit.chunk for hit in retrieve(config, question.question, question.question, chunks, bm25, ollama).hits]
        verdicts: list[str] = []
        for _ in range(repeat):
            verdict, raw, prompt_tokens, completion_tokens = is_relevant(
                client, token, model, RELEVANCE_VARIANT, question.question, context,
            )
            tokens += prompt_tokens + completion_tokens
            verdicts.append({True: "yes", False: "no", None: "bad_format"}[verdict])
        has_answer = kind == "question" and question.id != 7
        rows.append({"kind": kind, "id": question.id, "has_answer": has_answer, "verdicts": verdicts})
        print(f"[{kind} {question.id:>3}] ожидание={'да' if has_answer else 'нет'}  повторы: {verdicts}")
    unstable = [r["id"] for r in rows if len(set(r["verdicts"])) > 1]
    print(f"\nнестабильных примеров: {len(unstable)} из {len(rows)} {unstable}")
    print(f"токенов: {tokens}")
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = RESULTS_DIR / f"w5t4_gate_stability_{stamp}.json"
    path.write_text(json.dumps({"repeat": repeat, "tokens": tokens, "rows": rows}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(f"Результаты: {path.relative_to(PROJECT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
