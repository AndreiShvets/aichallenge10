"""Проверки гибрида без модели и без сети: правило переключения, защита от утечки, шлюз, каскад.

Шлюз поднимается на настоящем HTTP-сервере, но в unix-сокете каталога временных файлов и с заглушкой
облака; генерация подменяется заглушками с заранее заданными ответами.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import bench
import gateway
import hybrid
import llm
import main
import privacy
import private_index
from bench import Request
from gigachat_client import GigaChatError
from hybrid import CASCADE, CLOUD, Environment, Features, LOCAL, SearchResult, Settings, decide
from llm import Backend, Completion, GatewayBlocked, GatewayClient, GatewayUnreachable, LlmError
from privacy import PrivateGuard, private_prefixes, private_words, sensitive_reasons
from rag import DONT_KNOW_REPLY, RagAnswer
from retrieval import Chunk
from verify import Quote
from ollama_client import OllamaError


def chunk(chunk_id: str, text: str, source: str = "doc.md", section: str = "Раздел") -> Chunk:
    return Chunk(chunk_id, source, section, text, [])


FIRST = chunk("a:1", "Сервер chain слушает порт 8765.")
PRIVATE = chunk("private:health:1", "Стоматолог: 14 марта 2026 года в 15:30.", "private_notes/health.md", "Приёмы")
PUBLIC = chunk("b:1", "Сервер chain слушает порт 8765.", "w4t5/README.md", "Порты")
QUESTION = "Какой порт слушает сервер chain в w4t5?"


def rag_answer(text: str = "Порт 8765.", *, refused: bool = False, valid: bool = True,
               quotes: tuple[Quote, ...] = (Quote("doc.md", "Раздел", "a:1", "порт 8765", True),)) -> RagAnswer:
    return RagAnswer(text=text, found=not refused, refused=refused, quotes=list(quotes), valid=valid,
                     format_failed=not valid, retries=0, attempts=1, errors=[], attempt_log=[{"errors": []}],
                     prompt_tokens=600, completion_tokens=40, seconds=2.0, first_attempt_seconds=2.0,
                     prompt_seconds=1.0, prompt_chars=1500, prompt_tokens_est=600, context_tokens=600, truncated=False)


@dataclass
class Script:
    """Ответы локальной и облачной моделей по попыткам вызова."""

    local: tuple[str, ...] = ("ok",)
    cloud: tuple[str, ...] = ("ok",)
    error: Exception | None = None  # поднимается при вызове облака
    calls: list[tuple[str, str]] = None  # type: ignore[assignment]
    fitted: list[list[str]] = None  # type: ignore[assignment]  # источники фрагментов в промпте по вызовам

    def __post_init__(self) -> None:
        self.calls = []
        self.fitted = []

    def ask(self, backend: Backend, question: str, fitted: list[Any], retries: int, template: str = "base") -> RagAnswer:
        self.calls.append((backend.provider, backend.tag))
        self.fitted.append([item.chunk.source for item in fitted])
        kind = self.local[0] if backend.provider == "ollama" else self.cloud[0]
        if backend.provider != "ollama" and self.error is not None:
            raise self.error
        if kind == "refuse":
            return rag_answer(DONT_KNOW_REPLY, refused=True, quotes=())
        if kind == "bad_quote":
            return rag_answer("Порт 8080.", quotes=(Quote("doc.md", "Раздел", "a:1", "порт 9000", False),))
        if kind == "invalid":
            return rag_answer("", valid=False, quotes=())
        if kind == "invented":
            return rag_answer("Порт 8080.", quotes=(Quote("doc.md", "Раздел", "a:1", "порт 8765", True),))
        return rag_answer()


def environment(script: Script, gateway_client: Any = None, mode: str = "auto", offline: str = "") -> Environment:
    env = Environment(Settings(mode=mode, cloud="gigachat"), ollama=object(), chunks=[PUBLIC], bm25=None,  # type: ignore[arg-type]
                      private_chunks=[PRIVATE], private_bm25=None, gateway=gateway_client,  # type: ignore[arg-type]
                      offline_reason=offline, private_prefixes=private_prefixes([PRIVATE], [PUBLIC]))
    return env


def run(script: Script, env: Environment, question: str = QUESTION, *, private: bool = False,
        context: bool = True, general: bool = False, sensitive: list[str] | None = None) -> hybrid.Outcome:
    main_result = SearchResult([FIRST], 0.78, context, 12.0)
    private_result = SearchResult([PRIVATE] if private else [], 0.84 if private else 0.70, False, 6.0)

    def search(text: str, chunks: list[Chunk], bm25: Any, ollama: Any, top: int, by_prefix: bool = False) -> SearchResult:
        return private_result if top == hybrid.PRIVATE_K else main_result

    def complete(backend: Backend, prompt: str, schema: Any) -> Completion:
        script.calls.append((backend.provider, backend.tag))
        if backend.provider != "ollama" and script.error is not None:
            raise script.error
        return Completion(text="Свободный ответ.", prompt_tokens=50, completion_tokens=10, seconds=1.0)

    with patch.object(hybrid, "search", search), patch.object(hybrid, "ask", script.ask), \
            patch.object(hybrid, "complete", complete), \
            patch.object(hybrid, "private_words", lambda text, prefixes: ["крови"] if private else []), \
            patch.object(hybrid, "sensitive_reasons", lambda text: list(sensitive or [])), \
            patch.object(hybrid, "GENERAL_INTENT", _intent(general)):
        return hybrid.answer(question, env)


def _intent(general: bool) -> Any:
    class Match:
        def match(self, text: str) -> Any:
            return object() if general else None
    return Match()


class StubCloud:
    models = {"gigachat": "GigaChat", "veai": "OpenAI/gpt-6.1-terra"}

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int, bool, bool]] = []
        self.fail = False

    def providers(self) -> list[str]:
        return ["gigachat", "veai"]

    def online(self) -> dict[str, bool]:
        return {"gigachat": True, "veai": False}

    def chat(self, provider: str, prompt: str, max_tokens: int, json_schema: dict[str, Any] | None,
             json_mode: bool) -> dict[str, Any]:
        self.calls.append((provider, prompt, max_tokens, json_schema is not None, json_mode))
        if self.fail:
            raise GigaChatError("Не удалось подключиться")
        return {"text": '{"found": true}', "prompt_tokens": 120, "cached_prompt_tokens": 20,
                "completion_tokens": 5, "seconds": 0.01, "model": self.models[provider]}


class RouterTest(unittest.TestCase):
    def features(self, **changes: Any) -> Features:
        values: dict[str, Any] = dict(private=False, private_reason="", context_found=True, prompt_fits=True,
                                      prompt_tokens=900, general_intent=False)
        values.update(changes)
        return Features(**values)

    def test_offline_wins_over_everything(self) -> None:
        for features in (self.features(), self.features(private=True), self.features(context_found=False)):
            self.assertEqual(decide(features, Settings(), "офлайн: нет сети"), (LOCAL, "офлайн: нет сети"))

    def test_private_never_leaves_even_in_cloud_mode(self) -> None:
        route, reason = decide(self.features(private=True, private_reason="слова: крови"), Settings(mode="cloud"), "")
        self.assertEqual(route, LOCAL)
        self.assertIn("слова: крови", reason)
        self.assertIn("не покидают устройство", reason)

    def test_cloud_for_long_prompts_and_questions_outside_the_base(self) -> None:
        route, reason = decide(self.features(prompt_fits=False, prompt_tokens=5000), Settings(), "")
        self.assertEqual(route, CLOUD)
        self.assertIn("5000", reason)
        self.assertIn("4096", reason)
        route, reason = decide(self.features(context_found=False), Settings(), "")
        self.assertEqual(route, CLOUD)
        self.assertIn("вне базы", reason)

    def test_cascade_by_default_and_cloud_only_on_demand(self) -> None:
        self.assertEqual(decide(self.features(), Settings(), ""), (CASCADE, "каскад: локальная модель, при провале проверки — облако"))
        self.assertEqual(decide(self.features(), Settings(mode="cloud"), ""), (CLOUD, "режим «только облако»"))

    def test_general_intent_is_recognised_by_wording(self) -> None:
        for text in ("Напиши функцию на Python", "объясни разницу между TCP и UDP", "Сколько будет 17 умножить на 23?",
                     "Посоветуй три книги", "Переведи на английский: …"):
            with self.subTest(text=text):
                self.assertIsNotNone(hybrid.GENERAL_INTENT.match(text))
        for text in ("Сколько шагов агента допускается?", "Почему в w5t1 эмбеддинги не через GigaChat?",
                     "Какой порт слушает сервер?", "Назови код ошибки"):
            with self.subTest(text=text):
                self.assertIsNone(hybrid.GENERAL_INTENT.match(text))


class PrivacyTest(unittest.TestCase):
    def test_sensitive_patterns(self) -> None:
        text = "Почта alexey.smirnov.1988@example.com, телефон +7 (900) 123-45-67, карта 2200 7007 1234 5678, " \
               "ключ sk-test-0000000000000000000000000000, паспорт 4512 123456."
        self.assertEqual(sensitive_reasons(text), ["электронная почта", "телефон", "номер карты", "ключ или токен", "паспорт"])
        self.assertEqual(sensitive_reasons("Какой порт слушает сервер chain в w4t5?"), [])

    def test_private_words_follow_prefixes_but_not_public_vocabulary(self) -> None:
        prefixes = private_prefixes([chunk("p:1", "Стоматолог и ипотека выданы отделом № 12.", "private_notes/a.md")],
                                    [chunk("m:1", "Порт сервера и отделяется префикс.")])
        self.assertEqual(private_words("Когда приём у стоматолога и ипотека?", prefixes), ["стоматолога", "ипотека"])
        # «Отделяется» — общее слово базы; приставка из пяти букв ловила бы её через «отделом» из заметки.
        self.assertEqual(private_words("Каким символом отделяется префикс?", prefixes), [])
        self.assertEqual(private_words("Порт сервера?", prefixes), [])

    def test_guard_blocks_private_text_and_passes_public(self) -> None:
        guard = PrivateGuard([chunk("p:1", "Стоматолог Дмитрий Орлов, клиника Дентал", "private_notes/health.md", "Контакты")],
                             [chunk("m:1", "Сервер chain слушает порт")])
        self.assertEqual(guard.leak_reasons("Фрагменты:\nСтоматолог Дмитрий Орлов, клиника Дентал\nВопрос: когда приём?"),
                         ["слова из приватных заметок: дентал, дмитрий, клиника, орлов, стоматолог"])
        self.assertEqual(guard.leak_reasons("Сервер chain слушает порт 8765. Вопрос: какой порт?"), [])
        self.assertTrue(guard.leak_reasons("Мой пароль: sk-test-0000000000000000000000000000"))


class VerificationTest(unittest.TestCase):
    def test_numbers_and_names_must_come_from_quotes(self) -> None:
        self.assertEqual(hybrid.unsupported_terms("Порт 8765.", ["HTTP, порт 8765"]), [])
        self.assertEqual(hybrid.unsupported_terms("Порт 8080.", ["HTTP, порт 8765"]), ["8080"])
        self.assertEqual(hybrid.unsupported_terms("Модель nomic-embed-text, 768 измерений.", ["nomic-embed-text, 768 измерений"]), [])
        self.assertEqual(hybrid.unsupported_terms("Используется BERT.", ["модель nomic-embed-text"]), ["bert"])
        # Имена из самого вопроса цитировать не нужно: их принёс пользователь, а не выдумала модель.
        self.assertEqual(hybrid.unsupported_terms("Порт 8765 у сервера chain в w4t5.", ["--port 8765"],
                                                  "Какой порт слушает сервер chain в w4t5?"), [])

    def test_local_failures(self) -> None:
        self.assertEqual(hybrid.local_failures(rag_answer()), [])
        self.assertEqual(hybrid.local_failures(rag_answer(DONT_KNOW_REPLY, refused=True, quotes=())), ["отказ, хотя контекст найден"])
        self.assertEqual(hybrid.local_failures(rag_answer("", valid=False, quotes=())), ["формат не прошёл проверку после перезапросов"])
        failures = hybrid.local_failures(rag_answer("Порт 8080.", quotes=(Quote("d", "s", "a:1", "порт 9000", False),)))
        self.assertEqual(len(failures), 2)
        self.assertIn("цитата не найдена дословно", failures[0])
        self.assertEqual(hybrid.local_failures(rag_answer("Порт 8080.")), ["ответ не подтверждён цитатами: 8080"])


class PrivateRetrievalTest(unittest.TestCase):
    def test_prefix_channel_finds_the_note_despite_word_endings(self) -> None:
        # BM25 не связывает «стоматолога» с «Стоматолог», и вопрос о приёме находил только заметку «Семья».
        notes = private_index.split_note((Path(__file__).parent / "private_notes" / "health.md").read_text(encoding="utf-8"),
                                         "private_notes/health.md")
        ranking = hybrid.prefix_ranking("Когда у меня приём у стоматолога?", notes)
        self.assertEqual({hit.chunk.section for hit in ranking}, {"Приёмы", "Контакты врачей"})
        self.assertEqual(hybrid.prefix_ranking("Сколько будет 17 умножить на 23?", notes), [])

    def test_passing_mention_loses_to_the_note_where_the_word_is_key(self) -> None:
        access = chunk("a:1", "Домашний Wi-Fi: пароль falcon-lamp-74. Пароль роутера: routerAdmin2024.", "private_notes/access.md", "Доступы")
        work = chunk("w:1", "Пароли сдает администратор в четверг.", "private_notes/work_notes.md", "Процедуры")
        self.assertEqual([hit.chunk.source for hit in hybrid.prefix_ranking("Какой пароль от домашнего Wi-Fi?", [access, work])],
                         ["private_notes/access.md"])
        self.assertEqual(hybrid.prefix_ranking("код", [access]), [])  # совпадение короче шести букв не считается


class PrivateIndexTest(unittest.TestCase):
    def test_note_is_split_by_headings_and_long_sections_by_paragraphs(self) -> None:
        text = "<!-- комментарий -->\n# Финансы\n\nВступление без заголовка второго уровня.\n\n## Ипотека\n\n" + \
               "\n\n".join(f"Строка {number} " + "x" * 400 for number in range(6)) + "\n"
        notes = private_index.split_note(text, "private_notes/finance.md")
        self.assertTrue(all(note.source == "private_notes/finance.md" for note in notes))
        self.assertNotIn("комментарий", " ".join(note.text for note in notes))
        self.assertEqual(notes[0].section, "Финансы")
        self.assertTrue(all(note.section == "Ипотека" for note in notes[1:]))
        # Три абзаца по 408 символов влезают в чанк, четвёртый уже нет: раздел из шести даёт два чанка.
        self.assertEqual(len(notes), 3)
        self.assertTrue(all(len(note.text) <= private_index.MAX_CHARS + 20 for note in notes))


class GatewayTest(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.socket = str(root / "gateway.sock")
        self.token_file = root / "session.token"
        self.cloud = StubCloud()
        self.guard = PrivateGuard([PRIVATE], [PUBLIC])
        self.token = gateway.write_token(self.token_file)
        self.log = gateway.UsageLog(root / "gateway.jsonl")
        self.server = gateway.UnixHTTPServer(self.socket, gateway.make_handler(self.cloud, self.guard, self.token, self.log))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.client = GatewayClient(f"unix:{self.socket}", self.token_file)

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.folder.cleanup()

    def test_token_file_is_private_to_the_owner(self) -> None:
        self.assertEqual(self.token_file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(os.stat(self.socket).st_mode & 0o777, 0o600)

    def test_health_and_stats(self) -> None:
        health = self.client.health()
        assert health is not None
        self.assertEqual((health["providers"], health["online"]), (["gigachat", "veai"], {"gigachat": True, "veai": False}))
        self.assertEqual(self.client.stats()["forwarded"], 0)

    def test_chat_is_forwarded_and_logged(self) -> None:
        result = self.client.chat("gigachat", "Фрагменты:\nпорт 8765\nВопрос: какой порт?", 700, {"type": "object"}, True, "cascade")
        self.assertEqual((result.text, result.prompt_tokens, result.completion_tokens), ('{"found": true}', 120, 5))
        self.assertEqual(self.cloud.calls, [("gigachat", "Фрагменты:\nпорт 8765\nВопрос: какой порт?", 700, True, True)])
        stats = self.client.stats()
        self.assertEqual((stats["forwarded"], stats["chars_sent"]), (1, len("Фрагменты:\nпорт 8765\nВопрос: какой порт?")))
        self.assertEqual(stats["providers"]["gigachat"]["prompt_tokens"], 120)

    def test_private_payload_is_blocked_and_never_reaches_the_cloud(self) -> None:
        with self.assertRaises(GatewayBlocked) as caught:
            self.client.chat("gigachat", "Стоматолог: 14 марта 2026 года в 15:30.", 700, None, False, "cascade")
        self.assertIn("слова из приватных заметок", caught.exception.reasons[0])
        self.assertEqual(self.cloud.calls, [])
        self.assertEqual(self.client.stats()["blocked"], 1)

    def test_upstream_failure_is_reported_not_replaced(self) -> None:
        self.cloud.fail = True
        with self.assertRaises(llm.CloudUnavailable):
            self.client.chat("veai", "вопрос", 700, None, False)
        self.assertEqual(self.client.stats()["errors"], 1)

    def test_bad_requests(self) -> None:
        with self.assertRaises(LlmError):
            self.client.chat("sber", "вопрос", 700, None, False)
        wrong = GatewayClient(f"unix:{self.socket}", self.token_file.with_name("missing.token"))
        self.assertIsNone(wrong.health())
        with self.assertRaises(GatewayUnreachable):
            wrong.chat("gigachat", "вопрос", 700, None, False)
        self.assertEqual(GatewayClient(f"unix:{self.socket}.absent", self.token_file).health(), None)

    def test_complete_dispatches_to_the_gateway(self) -> None:
        backend = Backend("gigachat", "GigaChat", gateway=self.client, tag="direct")
        self.assertEqual(llm.complete(backend, "вопрос", None).text, '{"found": true}')
        self.assertEqual(self.cloud.calls[-1][0], "gigachat")


class CascadeTest(unittest.TestCase):
    def test_private_question_stays_on_the_device(self) -> None:
        script = Script(local=("refuse",))
        outcome = run(script, environment(script), private=True)
        self.assertEqual((outcome.route, outcome.answered_by, outcome.left_device), (LOCAL, LOCAL, False))
        self.assertIn("приватные данные", outcome.label)
        self.assertGreater(outcome.kept_chars, len(QUESTION))
        self.assertEqual([call[0] for call in script.calls], ["ollama"])

    def test_question_about_notes_sees_only_notes(self) -> None:
        # Документация «находится» и по личному вопросу (пороги задевает), но к заметкам она не относится.
        script = Script()
        run(script, environment(script), private=True, context=True)
        self.assertEqual(script.fitted, [["private_notes/health.md"]])

    def test_secret_in_a_docs_question_keeps_the_docs_context_locally(self) -> None:
        script = Script()
        outcome = run(script, environment(script), sensitive=["телефон"], context=True)
        self.assertEqual((outcome.answered_by, outcome.left_device), (LOCAL, False))
        self.assertEqual(script.fitted, [["doc.md"]])

    def test_plan_decides_before_any_generation(self) -> None:
        # Команда route показывает правило на вопросе за долю секунды — генерации быть не должно.
        script = Script()
        with patch.object(hybrid, "search", lambda text, chunks, bm25, ollama, top, by_prefix=False:
                          SearchResult([FIRST], 0.78, True, 12.0)), \
                patch.object(hybrid, "private_words", lambda text, prefixes: []), \
                patch.object(hybrid, "sensitive_reasons", lambda text: []):
            decision = hybrid.plan(QUESTION, environment(script))
        self.assertEqual((decision.route, decision.docs.hits, decision.words), (CASCADE, [FIRST], []))
        self.assertEqual(decision.features.prompt_tokens, hybrid.estimate_tokens(
            hybrid.build_answer_prompt(QUESTION, hybrid.fit_context([FIRST], None))))
        self.assertEqual(script.calls, [])

    def test_cascade_passes_locally(self) -> None:
        script = Script()
        outcome = run(script, environment(script))
        self.assertEqual((outcome.route, outcome.answered_by, outcome.left_device), (CASCADE, LOCAL, False))
        self.assertIn("проверка пройдена", outcome.route_reason)
        self.assertEqual(outcome.text, "Порт 8765.")
        self.assertEqual([call[0] for call in script.calls], ["ollama"])

    def test_cascade_goes_to_the_cloud_when_the_check_fails(self) -> None:
        for kind in ("refuse", "bad_quote", "invalid", "invented"):
            with self.subTest(kind=kind):
                script = Script(local=(kind,))
                outcome = run(script, environment(script))
                self.assertEqual((outcome.route, outcome.answered_by, outcome.left_device), (CASCADE, CLOUD, True))
                self.assertIn("не прошла проверку", outcome.route_reason)
                self.assertEqual([call for call in script.calls], [("ollama", ""), ("gigachat", "cascade")])

    def test_blocked_by_gateway_keeps_the_local_answer(self) -> None:
        script = Script(local=("refuse",), error=GatewayBlocked("нет", ["слова из приватных заметок: крови"]))
        outcome = run(script, environment(script))
        self.assertEqual((outcome.answered_by, outcome.left_device), (LOCAL, False))
        self.assertIn("шлюз не пропустил данные", outcome.label)
        self.assertIn("ответ локальный", outcome.label)

    def test_unreachable_gateway_switches_to_offline(self) -> None:
        for error in (GatewayUnreachable("шлюз не отвечает"), llm.CloudUnavailable("облако недоступно")):
            with self.subTest(error=type(error).__name__):
                script = Script(local=("refuse",), error=error)
                env = environment(script)
                outcome = run(script, env)
                self.assertEqual(outcome.answered_by, LOCAL)
                self.assertTrue(env.offline_reason.startswith("офлайн: облако недоступно"))

    def test_offline_never_calls_the_cloud(self) -> None:
        script = Script(local=("refuse",))
        outcome = run(script, environment(script, offline="офлайн: шлюз не отвечает"))
        self.assertEqual((outcome.route, outcome.answered_by), (LOCAL, LOCAL))
        self.assertEqual([call[0] for call in script.calls], ["ollama"])

    def test_general_question_goes_straight_to_the_cloud_or_to_a_local_free_answer(self) -> None:
        script = Script()
        outcome = run(script, environment(script), "Объясни разницу между TCP и UDP", context=False, general=True)
        self.assertEqual((outcome.route, outcome.answered_by, outcome.left_device), (CLOUD, CLOUD, True))
        self.assertEqual([call[0] for call in script.calls], ["gigachat"])
        script = Script()
        outcome = run(script, environment(script, offline="офлайн: нет сети"), "Объясни разницу", context=False, general=True)
        self.assertEqual(outcome.answered_by, LOCAL)
        self.assertIn("без проверки", outcome.route_reason)

    def test_cloud_mode_sends_everything_but_private_to_the_cloud(self) -> None:
        script = Script()
        outcome = run(script, environment(script, mode="cloud"))
        self.assertEqual((outcome.route, outcome.answered_by), (CLOUD, CLOUD))
        script = Script(local=("refuse",))
        outcome = run(script, environment(script, mode="cloud"), private=True)
        self.assertEqual((outcome.route, outcome.answered_by), (LOCAL, LOCAL))

    def test_sensitive_question_without_context_is_answered_locally_as_is(self) -> None:
        script = Script()
        env = environment(script)
        outcome = run(script, env, "Отправь напоминание на номер +7 (900) 123-45-67", context=False, sensitive=["телефон"])
        self.assertEqual(outcome.answered_by, LOCAL)

    def test_long_prompt_goes_to_the_cloud_with_full_context(self) -> None:
        script = Script(cloud=("ok",))
        env = environment(script)
        env.settings = Settings(num_ctx=200)  # промпт с полным контекстом — около 270 токенов
        outcome = run(script, env)
        self.assertEqual((outcome.route, outcome.answered_by), (CLOUD, CLOUD))
        self.assertEqual([call[0] for call in script.calls], ["gigachat"])


class BenchTest(unittest.TestCase):
    def row(self, request_id: str, category: str, **changes: Any) -> dict[str, Any]:
        values: dict[str, Any] = dict(id=request_id, category=category, route_expected="cascade", answer_expected=None,
                                      question="q", route=CASCADE, route_ok=True, answer_ok=None, answered_by=LOCAL,
                                      model="qwen2.5:7b", route_reason="", correct=True, private=False, left_device=False,
                                      sent_chars=0, kept_chars=1000, local_tokens=500, cloud_tokens=0, cloud_seconds=0.0,
                                      local_attempts=1, local_failures=[], refused=False, text="ответ", quotes=[], error="",
                                      seconds=1.0)
        values.update(changes)
        return values

    def test_summary_counts_who_answered_what_left_and_what_it_cost(self) -> None:
        rows = [self.row("p1", "private", private=True, route="local", route_expected="local", answer_expected="local",
                         answer_ok=True, kept_chars=700, correct=None),
                self.row("s1", "simple", answer_expected="local", answer_ok=True),
                self.row("c1", "complex", answered_by=CLOUD, model="GigaChat", left_device=True, sent_chars=2000, kept_chars=0,
                         cloud_tokens=1700, cloud_seconds=1.5, local_attempts=2),
                self.row("c2", "complex", answered_by=CLOUD, model="Veai terra", left_device=True, sent_chars=1500, kept_chars=0,
                         cloud_tokens=900, cloud_seconds=12.0, correct=False),
                self.row("g1", "general", route="cloud", route_expected="cloud", answer_expected="cloud", answer_ok=True,
                         answered_by=CLOUD, model="GigaChat", left_device=True, sent_chars=40, cloud_tokens=100)]
        summary = bench.summarize(rows, bench.prices(), {"calls": 3, "chars_sent": 3540, "blocked": 0})
        self.assertEqual((summary["requests"], summary["local"], summary["cloud"]), (5, 2, 3))
        self.assertEqual((summary["cloud_direct"], summary["cloud_after_local_failure"]), (1, 2))
        self.assertEqual(summary["local_share"], 0.4)
        self.assertEqual((summary["route_agreed"], summary["answers_agreed"], summary["answers_judged"]), (5, 3, 3))
        self.assertEqual((summary["correct"], summary["judged"]), (3, 4))
        self.assertEqual((summary["private"], summary["private_left_device"]), (1, 0))
        self.assertEqual((summary["chars_kept"], summary["chars_kept_private"], summary["chars_sent"]), (1700, 700, 3540))
        self.assertEqual(summary["gigachat_tokens"], 1800)
        self.assertEqual(summary["veai_seconds"], 12.0)
        # 1800 токенов GigaChat по 65 ₽ за миллион плюс 12 секунд Veai по 14 ₽ за минуту.
        self.assertEqual(summary["cloud_rub"], round(1800 / 1e6 * 65 + 12 / 60 * 14, 4))
        self.assertEqual(summary["gateway"]["calls"], 3)

    def test_row_of_separates_route_from_the_answering_side(self) -> None:
        request = Request("s1", "simple", "cascade", "local", None, QUESTION, [["8765"]])
        row = bench.row_of(request, hybrid.Outcome(QUESTION, route=CASCADE, answered_by=LOCAL, text="Порт 8765.", valid=True))
        self.assertEqual((row["route_ok"], row["answer_ok"], row["correct"]), (True, True, True))
        row = bench.row_of(request, hybrid.Outcome(QUESTION, route=CASCADE, answered_by=CLOUD, text="Порт 8765."))
        self.assertEqual((row["route_ok"], row["answer_ok"]), (True, False))

    def test_usage_delta_comes_from_the_gateway_journal(self) -> None:
        before = {"forwarded": 2, "blocked": 0, "chars_sent": 100,
                  "providers": {"gigachat": {"calls": 2, "prompt_tokens": 10, "completion_tokens": 1, "seconds": 1.0}}}
        after = {"forwarded": 3, "blocked": 1, "chars_sent": 250,
                 "providers": {"gigachat": {"calls": 3, "prompt_tokens": 60, "completion_tokens": 4, "seconds": 2.5}}}
        delta = bench.usage_delta(before, after)
        self.assertEqual((delta["calls"], delta["chars_sent"], delta["blocked"]), (1, 150, 1))
        self.assertEqual(delta["providers"]["gigachat"], {"calls": 1, "prompt_tokens": 50, "completion_tokens": 3, "seconds": 1.5})
        self.assertEqual(bench.usage_delta(None, after), {})


class ArgsTest(unittest.TestCase):
    def test_commands_and_both_flag_forms(self) -> None:
        options = main.parse_args(["ask", "Какой", "порт?"])
        self.assertEqual((options.command, options.question), ("ask", "Какой порт?"))
        options = main.parse_args(["route", "Какой", "порт?"])
        self.assertEqual((options.command, options.question), ("route", "Какой порт?"))
        options = main.parse_args(["bench", "--mode=cloud", "--cloud", "veai", "--tag", "all_cloud", "--count", "5",
                                   "--only", "general", "--gateway", "unix:/tmp/sock"])
        self.assertEqual((options.command, options.mode, options.cloud, options.tag, options.count, options.only), 
                         ("bench", "cloud", "veai", "all_cloud", 5, "general"))
        self.assertEqual(options.gateway, "unix:/tmp/sock")
        self.assertEqual(main.parse_args([]).command, "dialog")

    def test_bad_arguments(self) -> None:
        for argv in (["--boost"], ["--mode"], ["--mode", "price"], ["--cloud", "sber"], ["--count", "x"], ["--count", "0"],
                     ["--mode", "auto", "--mode", "local"], ["ask"], ["route"], ["go"], ["--budget", "много"], ["--only", "zzz"],
                     ["--count", "3"]):
            with self.subTest(argv=argv), self.assertRaises(main.AppError):
                main.parse_args(argv)

    def test_settings_follow_options(self) -> None:
        settings = main.settings_of(main.parse_args(["--model=llama3.2:3b", "--budget", "full", "--num-ctx", "2048"]))
        self.assertEqual((settings.model, settings.budget, settings.num_ctx), ("llama3.2:3b", "full", 2048))


class DialogTest(unittest.TestCase):
    def test_session_stats_counts_both_sides(self) -> None:
        # Проверка появилась после падения /stats в реальном офлайн-сеансе: константа не была импортирована.
        stats = main.session_stats([
            hybrid.Outcome("а", answered_by=LOCAL, kept_chars=100, local_tokens=5, private=True),
            hybrid.Outcome("б", answered_by=CLOUD, sent_chars=200, cloud_tokens=7)])
        self.assertIn("локально 1, в облаке 1, ошибок 0", stats)
        self.assertIn("Ушло в облако: 200 символов в 1 запросах", stats)
        self.assertIn("Осталось на устройстве: 100 символов, из них приватных: 100", stats)
        self.assertIn("локальная модель 5, облако 7", stats)

    def test_status_names_the_offline_reason(self) -> None:
        env = environment(Script(), offline="офлайн: шлюз не отвечает")
        lines = "\n".join(main.status_lines(env))
        self.assertIn("ОБЛАКО НЕДОСТУПНО — офлайн: шлюз не отвечает", lines)
        env.offline_reason = ""
        self.assertNotIn("ОБЛАКО НЕДОСТУПНО", "\n".join(main.status_lines(env)))

    def test_silent_gateway_is_not_reported_as_missing_keys(self) -> None:
        env = environment(Script(), gateway_client=GatewayClient("unix:/tmp/w6t5_absent.sock", Path("/tmp/w6t5_absent.token")))
        lines = "\n".join(main.status_lines(env))
        self.assertIn("Шлюз облака: unix:/tmp/w6t5_absent.sock — не отвечает.", lines)
        self.assertNotIn("нет ключей", lines)


class IndexDependenciesTest(unittest.TestCase):
    def test_gateway_reports_a_missing_private_index_clearly(self) -> None:
        with patch.object(private_index, "ensure", side_effect=OllamaError("нет связи с Ollama")):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(gateway.main(["--listen", "unix:/tmp/w6t5_test_absent.sock", "--token-file",
                                               "/tmp/w6t5_test_absent.token", "--log", "/tmp/w6t5_test_absent.jsonl"]), 1)
        self.assertIn("Ollama", err.getvalue())
        self.assertFalse(os.path.exists("/tmp/w6t5_test_absent.sock"))


if __name__ == "__main__":
    unittest.main()
