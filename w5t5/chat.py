"""Мини-чат с RAG, историей диалога и памятью задачи (CLI).

Каждое сообщение проходит шаги:
  1. восстановление полного вопроса из истории (rewrite.py);
  2. поиск по восстановленному вопросу (vector+bm25+filter);
  3. необязательный гейт релевантности (--gate / /gate on);
  4. ответ с цитатами и источниками (rag.py), память задачи — в промпте.

Запуск:
  python3 chat.py                 # гейт выключен
  python3 chat.py --gate          # гейт включён с самого начала
  python3 chat.py --state-dir DIR # отдельная папка состояния (для сценариев)
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gigachat_client import DEFAULT_SCOPE, GigaChatClient, GigaChatError, TOKEN_CACHE_FILE, default_ca_cert_files
from memory import AppError, TaskMemory, advance_stage, load_memory, save_memory
from ollama_client import OllamaClient, OllamaError
from pipeline import Config, retrieve
from rag import Answer, RagError, answer_from_memory, ask
from retrieval import Bm25Index, Chunk, Hit, RetrievalError, load_chunks
from rewrite import BASE, TASK, rewrite_question
from verify import verify_quote
from veai_client import VeaiClient, VeaiError

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_STATE_DIR = PROJECT_DIR / "state"
DEFAULT_MODEL = "GigaChat"
STRATEGY = "structure"
SEARCH = Config("vector+bm25+filter", lexical=True, threshold=True, rewrite=False)
HISTORY_KEEP = 30
HELP = """Команды:
  /gate on|off|status  — гейт релевантности перед ответом
  /goal ТЕКСТ          — записать цель задачи
  /constraint ТЕКСТ    — добавить ограничение
  /fact КЛЮЧ=ЗНАЧЕНИЕ  — записать уточнённый факт
  /stage               — перейти к следующему этапу
  /memory              — показать память задачи
  /reset               — очистить историю диалога (память задачи остаётся)
  /quit                — выйти"""


@dataclass
class Reply:
    answer: str
    query: str
    sources: list[str]
    quotes: list[str]
    refused: bool
    gate_verdict: str
    tokens: int
    hits: list[Hit] = field(default_factory=list)


@dataclass
class Session:
    state_dir: Path
    model: str
    gate: bool
    client: GigaChatClient
    token: str
    chunks: list[Chunk]
    bm25: Bm25Index
    ollama: OllamaClient
    turns: list[dict[str, str]] = field(default_factory=list)
    memory: TaskMemory = field(default_factory=TaskMemory)
    tokens_used: int = 0

    @property
    def history_path(self) -> Path:
        return self.state_dir / "history.json"

    @property
    def memory_path(self) -> Path:
        return self.state_dir / "memory.json"


def find_env_file(start: Path) -> Path:
    for directory in (start, *start.parents):
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
    raise AppError(f"Файл .env не найден ни в {start}, ни в его родительских папках.")


def load_env_file(path: Path) -> None:
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


class VeaiChat:
    """Адаптер Veai к интерфейсу GigaChatClient: тот же chat(token, model, prompt, ...).

    У Veai ключ передаётся в самом клиенте, поэтому токен здесь не нужен.
    """

    def __init__(self, client: VeaiClient) -> None:
        self.client = client

    def get_access_token(self) -> str:
        return self.client.api_key

    def chat(self, token: str, model: str, prompt: str, max_tokens: int | None = None, **_: Any) -> dict[str, Any]:
        return self.client.chat(model, prompt, max_tokens=max_tokens)


VEAI_MODEL_PREFIXES = ("Anthropic/", "OpenAI/", "Google/", "Qwen/", "DeepSeek/", "Moonshot/", "Z.AI/")


def open_session(state_dir: Path, model: str, gate: bool) -> Session:
    load_env_file(find_env_file(PROJECT_DIR))
    client: GigaChatClient | VeaiChat
    if model.startswith(VEAI_MODEL_PREFIXES):
        key = os.environ.get("VEAI_CREDENTIALS", "").strip()
        if not key:
            raise AppError("В .env не найден ключ VEAI_CREDENTIALS.")
        client = VeaiChat(VeaiClient(key))
    else:
        credentials = os.environ.get("GIGACHAT_CREDENTIALS")
        if not credentials:
            raise AppError("В .env не найден ключ GIGACHAT_CREDENTIALS.")
        client = GigaChatClient(
            credentials=credentials,
            scope=os.environ.get("GIGACHAT_SCOPE", "").strip() or DEFAULT_SCOPE,
            ca_cert_files=default_ca_cert_files(),
            token_cache_file=TOKEN_CACHE_FILE,
        )
    chunks = load_chunks(STRATEGY)
    state_dir.mkdir(parents=True, exist_ok=True)
    session = Session(
        state_dir=state_dir,
        model=model,
        gate=gate,
        client=client,
        token=client.get_access_token(),
        chunks=chunks,
        bm25=Bm25Index(chunks),
        ollama=OllamaClient(),
        memory=load_memory(state_dir / "memory.json"),
    )
    session.turns = load_turns(session.history_path)
    return session


def load_turns(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AppError(f"Файл истории повреждён: {path}: {exc}") from exc
    return [dict(turn) for turn in data]


def save_turns(session: Session) -> None:
    session.history_path.write_text(
        json.dumps(session.turns[-HISTORY_KEEP:], ensure_ascii=False, indent=2), encoding="utf-8",
    )


def search(session: Session, query: str) -> list[Hit]:
    return retrieve(SEARCH, query, query, session.chunks, session.bm25, session.ollama).hits


def describe(chunk: Chunk) -> str:
    return f"{chunk.source} · {chunk.section or '—'} · {chunk.chunk_id}"


def quotes_of(answer: Answer, chunks: list[Chunk]) -> list[str]:
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    return [
        f"{'✓' if verify_quote(quote, by_id) else '✗ не найдена в источнике'} {quote.chunk_id}: «{quote.quote}»"
        for quote in answer.quotes
    ]


def process_message(session: Session, message: str) -> Reply:
    """Один ход диалога: восстановить вопрос, искать, ответить с источниками."""
    query = message
    kind = BASE
    tokens = 0
    if session.turns:
        rewritten = rewrite_question(session.client, session.token, session.model, session.turns, message)
        kind, query, tokens = rewritten.kind, rewritten.question, rewritten.tokens
    if kind == TASK:
        answer = answer_from_memory(session.client, session.token, session.model, message, session.memory.render())
        tokens += answer.prompt_tokens + answer.completion_tokens
        session.tokens_used += tokens
        session.turns.append({"user": message, "query": TASK, "answer": answer.text})
        save_turns(session)
        return Reply(answer=answer.text, query=TASK, sources=[], quotes=[], refused=False,
                     gate_verdict="off", tokens=tokens)
    hits = search(session, query)
    chunks = [hit.chunk for hit in hits]
    answer = ask(
        session.client, session.token, session.model, query, chunks,
        relevance_gate=session.gate, memory=session.memory.render(),
    )
    tokens += answer.prompt_tokens + answer.completion_tokens
    session.tokens_used += tokens
    session.turns.append({"user": message, "query": query, "answer": answer.text})
    save_turns(session)
    return Reply(
        answer=answer.text,
        query=query,
        sources=[describe(chunk) for chunk in chunks],
        quotes=quotes_of(answer, chunks),
        refused=answer.refused,
        gate_verdict=answer.gate_verdict,
        tokens=tokens,
        hits=hits,
    )


def print_reply(reply: Reply) -> None:
    print(reply.answer)
    if reply.query:
        print(f"[поиск по: {reply.query}]")
    print("Источники (фрагменты, переданные модели):")
    for source in reply.sources:
        print(f"  - {source}")
    if reply.quotes:
        print("Цитаты:")
        for quote in reply.quotes:
            print(f"  {quote}")
    if reply.query == TASK:
        print("Источник: память задачи (поиск по базе не выполнялся)")
    if reply.gate_verdict != "off":
        print(f"[гейт: {reply.gate_verdict}]")


def handle_command(session: Session, line: str) -> bool:
    """Возвращает False, если нужно выйти из чата."""
    name, _, rest = line.partition(" ")
    rest = rest.strip()
    if name in ("/quit", "/exit"):
        return False
    if name == "/help":
        print(HELP)
    elif name == "/gate":
        if rest in ("on", "off"):
            session.gate = rest == "on"
        print(f"гейт релевантности: {'включён' if session.gate else 'выключен'}")
    elif name == "/goal":
        session.memory.goal = rest
        save_memory(session.memory_path, session.memory)
        print("цель записана")
    elif name == "/constraint":
        session.memory.constraints.append(rest)
        save_memory(session.memory_path, session.memory)
        print("ограничение записано")
    elif name == "/fact":
        key, sep, value = rest.partition("=")
        if not sep:
            raise AppError("Формат: /fact КЛЮЧ=ЗНАЧЕНИЕ")
        session.memory.facts[key.strip()] = value.strip()
        save_memory(session.memory_path, session.memory)
        print("факт записан")
    elif name == "/stage":
        print(f"этап: {advance_stage(session.memory)}")
        save_memory(session.memory_path, session.memory)
    elif name == "/memory":
        print(session.memory.render())
    elif name == "/reset":
        session.turns = []
        save_turns(session)
        print("история очищена, память задачи сохранена")
    else:
        print(f"Неизвестная команда {name}. {HELP}")
    return True


def parse_args(argv: list[str]) -> dict[str, Any]:
    options: dict[str, Any] = {"model": None, "gate": False, "state_dir": DEFAULT_STATE_DIR}
    index = 0
    while index < len(argv):
        name, sep, value = argv[index].partition("=")
        if name == "--gate":
            options["gate"] = True
            index += 1
            continue
        if name == "--no-gate":
            options["gate"] = False
            index += 1
            continue
        if name not in ("--model", "--state-dir"):
            raise AppError(f"Неизвестный аргумент {name}. Доступны: --model, --state-dir, --gate, --no-gate.")
        if not sep:
            index += 1
            if index >= len(argv):
                raise AppError(f"Аргумент {name} требует значение.")
            value = argv[index]
        if name == "--model":
            options["model"] = value
        else:
            options["state_dir"] = Path(value)
        index += 1
    return options


def repl(session: Session) -> None:
    print("Мини-чат с RAG. /help — команды, /quit — выход.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line.startswith("/"):
            if not handle_command(session, line):
                break
            continue
        print_reply(process_message(session, line))
    print(f"всего токенов: {session.tokens_used}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        options = parse_args(sys.argv[1:] if argv is None else argv)
        model = options["model"] or os.environ.get("GIGACHAT_MODEL", "").strip() or DEFAULT_MODEL
        session = open_session(options["state_dir"], model, options["gate"])
        repl(session)
        return 0
    except (AppError, RagError, RetrievalError, GigaChatError, VeaiError, OllamaError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
