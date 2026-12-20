"""Проверки сервиса без моделей и без сети: правило переключения, поиск, HTTP-API, соответствие контракту.

Модели заменены заглушками с заранее заданными ответами; HTTP-сервер поднимается настоящий,
но на свободном порту в потоке и без журнала.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import api  # noqa: E402
from agent import build_agent  # noqa: E402
import assistant as assistant_module  # noqa: E402
import rag  # noqa: E402
from assistant import Answer, Assistant, Retrieval, build_assistant  # noqa: E402
from config import ServiceError, Settings, load_settings  # noqa: E402
from gigachat_client import GigaChatError  # noqa: E402
from llm import Backend, Completion, LlmError  # noqa: E402
from ollama_client import OllamaError  # noqa: E402
from retrieval import Chunk  # noqa: E402

QUESTION = "Какой порт слушает сервер chain в w4t5?"
ALIEN = "Кто написал Мастера и Маргариту?"
PORT_LINE = "| `chain` | поиск и сводка из w4t4 | HTTP, порт 8765 |"
CHUNKS = [
    Chunk("a:1", "w4t5/README.md", "Серверы", PORT_LINE, [1.0, 0.0, 0.0, 0.0]),
    Chunk("b:1", "w5t1/README.md", "Нарезка", "Фиксированная нарезка: окно 600 символов.", [0.0, 1.0, 0.0, 0.0]),
]


def settings(**changes: Any) -> Settings:
    base = Settings(host="127.0.0.1", port=0, ollama_url="http://127.0.0.1:11434", local_model="qwen2.5:7b",
                    cloud_model="GigaChat", embed_model="nomic-embed-text", gigachat_credentials="",
                    gigachat_scope="GIGACHAT_API_PERS", index_dir=BACKEND_DIR.parent / "openapi",
                    openapi_file=BACKEND_DIR.parent / "openapi" / "openapi.yaml", num_ctx=4096, budget=500,
                    max_tokens=700, retries=0, stub=True)  # без перезапросов: один вызов модели — один шаг сценария
    return replace(base, **changes)


def completion(quote: str = PORT_LINE, found: bool = True) -> Completion:
    parsed = {"found": found, "answer": quote or "", "sources": [{"n": 1, "quote": quote}]}
    if not found:
        parsed["sources"] = []
    return Completion(text=json.dumps(parsed, ensure_ascii=False))


def scripted(*responses: Completion | Exception) -> Any:
    """Заглушка вызова модели: по одному ответу на вызов, по порядку; последний повторяется."""
    queue = list(responses)

    def fake(backend: Backend, prompt: str, schema: dict[str, Any] | None) -> Completion:
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        fake.calls += 1  # type: ignore[attr-defined]
        if isinstance(item, Exception):
            raise item
        return item

    fake.calls = 0  # type: ignore[attr-defined]
    return fake


DEFAULT_CLOUD = object()  # «облако не задано» отличается от «облака нет» (cloud=None)


def make_assistant(embedder: Any = None, cloud: Any = DEFAULT_CLOUD) -> Assistant:
    """Индекс из двух chunks, локальная и облачная модели — заглушки."""
    if embedder is None:
        embedder = lambda text: CHUNKS[0].vector  # noqa: E731 — вопрос совпадает с первым чанком
    return Assistant(settings(), CHUNKS, embedder, Backend("stub", "заглушка"),
                     Backend("stub", "облако") if cloud is DEFAULT_CLOUD else cloud)


class SwitchRuleTest(unittest.TestCase):
    def test_question_outside_the_course_is_answered_by_rules_without_models(self) -> None:
        embedder = lambda text: [0.0, 0.0, 1.0, 0.0]  # noqa: E731 — ортогонален всему индексу
        fake = scripted(completion())
        with patch.object(rag, "complete", fake):
            answer = make_assistant(embedder).ask(ALIEN)
        self.assertEqual((answer.answered_by, answer.found, answer.sources, answer.model), ("rules", False, [], ""))
        self.assertEqual(answer.retrieval.best_cosine, 0.0)
        self.assertEqual(fake.calls, 0)  # модели не вызывались

    def test_local_answer_that_passes_checks_stays_local(self) -> None:
        fake = scripted(completion())
        with patch.object(rag, "complete", fake):
            answer = make_assistant().ask(QUESTION)
        self.assertEqual((answer.answered_by, answer.found, answer.cloud_failed, answer.local_failures),
                         ("local", True, False, []))
        self.assertEqual(answer.sources, [{"source": "w4t5/README.md", "section": "Серверы", "quote": PORT_LINE,
                                           "verified": True}])
        self.assertEqual(answer.retrieval.to_dict(), {"method": "vector+bm25", "best_cosine": 1.0, "fragments": 1})

    def test_failed_check_sends_the_question_to_the_cloud(self) -> None:
        invented = Completion(text=json.dumps({"found": True, "answer": "Порт 9000.",
                                               "sources": [{"n": 1, "quote": "порт 9999"}]}, ensure_ascii=False))
        fake = scripted(invented, completion())  # локальная — с неверной цитатой, облако — верно
        with patch.object(rag, "complete", fake):
            answer = make_assistant().ask(QUESTION)
        self.assertEqual(answer.answered_by, "cloud")
        self.assertEqual(answer.model, "облако")
        self.assertEqual(len(answer.local_failures), 2)  # цитата не дословна и число не из цитат
        self.assertTrue(all(source["verified"] for source in answer.sources))

    def test_silent_cloud_returns_the_local_answer_with_its_flaws_listed(self) -> None:
        fake = scripted(completion(quote="порт 9999"), LlmError("сети нет"))
        with patch.object(rag, "complete", fake):
            answer = make_assistant().ask(QUESTION)
        self.assertEqual((answer.answered_by, answer.cloud_failed), ("local", True))
        self.assertTrue(answer.local_failures)
        self.assertEqual(answer.sources[0]["verified"], False)  # замечание видно и в цитате

    def test_silent_local_model_goes_straight_to_the_cloud(self) -> None:
        fake = scripted(LlmError("Ollama не отвечает"), completion())
        with patch.object(rag, "complete", fake):
            answer = make_assistant().ask(QUESTION)
        self.assertEqual(answer.answered_by, "cloud")
        self.assertGreaterEqual(answer.local_attempts, 1)

    def test_nobody_answering_is_an_error_for_the_api_to_report(self) -> None:
        fake = scripted(LlmError("Ollama не отвечает"))
        with patch.object(rag, "complete", fake), self.assertRaises(LlmError):
            make_assistant().ask(QUESTION)

    def test_cloud_is_not_configured(self) -> None:
        fake = scripted(completion(quote="порт 9999"))
        with patch.object(rag, "complete", fake):
            answer = make_assistant(cloud=None).ask(QUESTION)
        self.assertEqual((answer.answered_by, answer.cloud_failed), ("local", True))

    def test_honest_local_refusal_is_checked_by_the_cloud(self) -> None:
        # Локальная модель отказалась, хотя контекст найден; облако отказалось тоже — отказ честный.
        fake = scripted(completion(found=False), completion(found=False))
        with patch.object(rag, "complete", fake):
            answer = make_assistant().ask(QUESTION)
        self.assertEqual((answer.answered_by, answer.found, answer.sources), ("cloud", False, []))
        self.assertEqual(answer.local_failures, ["отказ, хотя контекст найден"])


class RetrievalTest(unittest.TestCase):
    def test_without_embeddings_only_bm25_remains_and_it_is_visible(self) -> None:
        def broken(text: str) -> list[float]:
            raise LlmError("Ollama не отвечает")
        # Слова вопроса не встречаются в индексе: контекста нет — ответило правило.
        # Имя задания этого не меняет, если и в его документах совпадений нет.
        for question in ("zzz qqq ww", "zzz qqq ww в w4t5"):
            with patch.object(rag, "complete", scripted(completion())):
                answer = make_assistant(broken).ask(question)
            self.assertEqual((answer.retrieval.method, answer.answered_by), ("bm25", "rules"), question)
        # А когда документ назван и слова в нём есть, контекст найден и без векторного канала.
        with patch.object(rag, "complete", scripted(completion())):
            named = make_assistant(broken).ask(QUESTION)
        self.assertEqual((named.retrieval.method, named.answered_by), ("bm25", "local"))

    def test_unreachable_flag_separates_a_dead_model_from_a_bad_answer(self) -> None:
        with patch.object(rag, "complete", scripted(Completion(text="не JSON"))):
            bad = rag.ask(Backend("stub", "заглушка"), QUESTION, [], 1)
        self.assertTrue(bad.format_failed)
        self.assertFalse(bad.unreachable)
        with patch.object(rag, "complete", scripted(LlmError("нет связи"))):
            dead = rag.ask(Backend("stub", "заглушка"), QUESTION, [], 2)
        self.assertTrue(dead.unreachable)
        self.assertTrue(dead.format_failed)

    def test_stub_mode_runs_the_whole_pipeline_on_the_real_index(self) -> None:
        # Так сервис работает в CI: настоящие индекс и конвейер, модели — заглушки.
        with patch.dict("os.environ", {"MODEL_PROVIDER": "stub"}):
            built = build_assistant(load_settings())
        self.assertEqual(len(built.chunks), 512)
        self.assertEqual(built.ask("zzz qqq ww").answered_by, "rules")  # нет ни векторного, ни лексического попадания
        answer = built.ask(QUESTION)
        # Заглушка эмбеддера отвечает, поэтому идут оба канала; сходство с индексом при этом около нуля.
        self.assertEqual(answer.answered_by, "local")
        self.assertEqual(answer.retrieval.method, "vector+bm25")
        self.assertLess(answer.retrieval.best_cosine, assistant_module.COSINE_THRESHOLD)
        self.assertTrue(answer.sources[0]["verified"])
        self.assertEqual(answer.answer, answer.sources[0]["quote"])

    def test_named_task_limits_retrieval_to_its_docs_and_the_course_overview(self) -> None:
        chunks = [
            Chunk("t:1", "w4t5/README.md", "w4t5 — оркестрация", "Порт 8799 у трекера.", [1.0, 0.0]),
            Chunk("t:2", "w5t1/README.md", "w5t1 — индексация", "Две стратегии нарезки: по 600 символов.", [0.0, 1.0]),
            Chunk("t:3", "README.md", "Задачи", "| w5t1 | индексация документов |", [0.6, 0.6]),
            Chunk("t:4", "AGENTS.md", "Структура", "| w1t1 | Авторизация в GigaChat API |", [0.5, 0.5]),
        ]
        service = Assistant(settings(), chunks, lambda text: [1.0, 1.0], Backend("stub", "заглушка"), None)
        # Имя задания в вопросе: только его документы; обзорные файлы — лишь когда своих нет.
        self.assertEqual([chunk.chunk_id for chunk in service._pool("О чём задание w5t1?")], ["t:2"])
        self.assertEqual([chunk.chunk_id for chunk in service._pool("Какая тема задания w1t1?")], ["t:4"])
        self.assertEqual(service._pool("Какая тема задания w6t1?"), [])  # незнакомое задание — пустой пул
        unknown = service.retrieve("Какая тема задания w6t1?")
        self.assertEqual((unknown.hits, unknown.context_found), ([], False))
        # Внутри названной папки порог веса BM25 не действует: любой фрагмент — уже контекст.
        self.assertTrue(service.retrieve("Какие две стратегии нарезки в w5t1?").context_found)
        hits = service.retrieve("Какие две стратегии нарезки в w5t1?").hits
        self.assertTrue(hits and all(hit.source == "w5t1/README.md" for hit in hits))
        self.assertIs(service._pool("Что такое чанк?"), chunks)


class ChecksTest(unittest.TestCase):
    def test_terms_from_the_question_need_no_quote(self) -> None:
        self.assertEqual(assistant_module.unsupported_terms("Порт 8765 у сервера chain в w4t5.", ["--port 8765"], QUESTION), [])
        self.assertEqual(assistant_module.unsupported_terms("Порт 8080.", ["--port 8765"]), ["8080"])

    def test_a_fact_from_the_cited_fragment_counts_even_if_the_quote_misses_it(self) -> None:
        # Модель ответила верно, но процитировала соседнее предложение того же фрагмента.
        payload = json.dumps({"found": True, "answer": "Порт 8765.",
                              "sources": [{"n": 1, "quote": "поиск и сводка из w4t4"}]}, ensure_ascii=False)
        with patch.object(rag, "complete", scripted(Completion(text=payload))):
            answer = make_assistant().ask(QUESTION)
        self.assertEqual((answer.answered_by, answer.local_failures, answer.sources[0]["verified"]),
                         ("local", [], True))

    def test_an_answer_made_only_of_the_question_words_is_rejected(self) -> None:
        repeats = assistant_module.repeats_question
        self.assertTrue(repeats("три слоя памяти", "Какие три слоя памяти выделяются в w3t1?"))
        self.assertFalse(repeats("краткосрочная, рабочая и долговременная", "Какие три слоя памяти выделяются в w3t1?"))
        self.assertFalse(repeats("8799", "Какой порт слушает трекер в w4t5?"))
        self.assertFalse(repeats("fixed, structure", "Какие две стратегии нарезки сравниваются в w5t1?"))
        payload = json.dumps({"found": True, "answer": "порт chain",
                              "sources": [{"n": 1, "quote": PORT_LINE}]}, ensure_ascii=False)
        with patch.object(rag, "complete", scripted(Completion(text=payload), Completion(text=payload))):
            answer = make_assistant(cloud=None).ask(QUESTION)
        self.assertIn("ответ повторяет вопрос, не называя того, о чём спрашивают", answer.local_failures)

    def test_a_list_question_needs_a_list_answer(self) -> None:
        missing = assistant_module.list_missing
        self.assertTrue(missing("три слоя с отдельными хранилищами", "Какие три слоя памяти выделяются в w3t1?"))
        self.assertFalse(missing("краткосрочная, рабочая и долговременная", "Какие три слоя памяти выделяются в w3t1?"))
        self.assertFalse(missing("0, 0.7 и 1.2", "Какие температуры сравниваются в w1t4?"))
        self.assertFalse(missing("оркестрация MCP", "Какая тема задания w4t5?"))
        payload = json.dumps({"found": True, "answer": "два сервера с разными инструментами",
                              "sources": [{"n": 1, "quote": PORT_LINE}]}, ensure_ascii=False)
        with patch.object(rag, "complete", scripted(Completion(text=payload))):
            answer = make_assistant(cloud=None).ask("Какие серверы слушают порты в w4t5?")
        self.assertIn("вопрос требует перечисления, а ответ его не содержит", answer.local_failures)

    def test_prompt_asks_for_complete_answers_and_explains_headings(self) -> None:
        instructions = rag.INSTRUCTIONS.lower()
        self.assertIn("перечисли все", instructions)
        self.assertIn("называет тему задания", instructions)

    def test_default_context_budget_shows_more_than_two_fragments(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(load_settings().budget, 800)

    def test_health_reports_missing_models(self) -> None:
        class FakeOllama:
            def list_models(self) -> list[str]:
                return ["qwen2.5:7b"]
        service = Assistant(settings(stub=False), CHUNKS, lambda text: [1.0, 0, 0, 0], Backend("stub", "x"), None,
                            FakeOllama())  # type: ignore[arg-type]
        health = service.health()
        self.assertEqual((health["status"], health["local"]["ok"], health["embedder"]["ok"], health["cloud"]["ok"]),
                         ("degraded", True, False, False))

    def test_health_survives_a_dead_ollama(self) -> None:
        class DeadOllama:
            def list_models(self) -> list[str]:
                raise OllamaError("нет связи")
        service = Assistant(settings(stub=False), CHUNKS, lambda text: [1.0, 0, 0, 0], Backend("stub", "x"), None,
                            DeadOllama())  # type: ignore[arg-type]
        self.assertEqual(service.health()["status"], "degraded")

    def test_probe_reports_a_broken_cloud_key(self) -> None:
        class BrokenClient:
            def get_access_token(self, use_cache: bool = True) -> str:
                raise GigaChatError("HTTP 401 при запросе авторизации")

        cloud = Backend("gigachat", "GigaChat", gigachat=BrokenClient())  # type: ignore[arg-type]
        self.assertIn("HTTP 401", cloud.probe() or "")
        self.assertIsNone(Backend("stub", "заглушка").probe())

    def test_health_checks_the_cloud_key_and_caches_the_failure(self) -> None:
        class FakeOllama:
            def list_models(self) -> list[str]:
                return ["qwen2.5:7b", "nomic-embed-text"]

        probe = Mock(return_value="облако не авторизуется: HTTP 401")
        with patch.object(Backend, "probe", probe):
            service = Assistant(settings(stub=False), CHUNKS, lambda text: [1.0, 0, 0, 0], Backend("stub", "x"),
                                Backend("gigachat", "GigaChat"), FakeOllama())  # type: ignore[arg-type]
            first = service.health()["cloud"]
            second = service.health()["cloud"]
        # «Ключ задан» — не «ключ работает»: нерабочий ключ виден в health, но авторизация
        # не повторяется при каждом опросе.
        self.assertEqual((first["ok"], first["detail"]), (False, "облако не авторизуется: HTTP 401"))
        self.assertEqual(second, first)
        self.assertEqual(probe.call_count, 1)

    def test_settings_reject_bad_numbers_and_accept_full_budget(self) -> None:
        with patch.dict("os.environ", {"PORT": "0"}):
            with self.assertRaises(ServiceError):
                load_settings()
        with patch.dict("os.environ", {"BUDGET": "full"}):
            self.assertIsNone(load_settings().budget)
        with patch.dict("os.environ", {"BUDGET": "много"}):
            with self.assertRaises(ServiceError):
                load_settings()


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        service = make_assistant()
        # Агент на заглушке модели и с заметками во временном файле: диалоги и заметки проверяются без сети.
        agent = build_agent(replace(settings(), notes_file=Path(tempfile.mkdtemp()) / "notes.json"), service)
        cls.route = api.Route(service, agent, agent.notes, settings().openapi_file, quiet=True, map_file=settings().map_file)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), api.make_handler(cls.route))
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def call(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None,
             raw: bool = False) -> tuple[int, Any]:
        request = urllib.request.Request(self.url + path, data=body, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                text = response.read().decode("utf-8")
                return response.status, text if raw else json.loads(text)
        except urllib.error.HTTPError as exc:
            payload = exc.read().decode("utf-8")
            return exc.code, payload if raw or not payload.startswith("{") else json.loads(payload)

    def test_health_and_contract_are_served(self) -> None:
        with patch.object(rag, "complete", scripted(completion())):
            status, health = self.call("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual((health["status"], health["index"]["chunks"]), ("ok", 2))
        status, spec = self.call("GET", "/api/openapi.yaml", raw=True)
        self.assertEqual(status, 200)
        self.assertTrue(spec.startswith("openapi: 3.1.0"))

    def test_course_map_is_served_from_the_built_file(self) -> None:
        status, payload = self.call("GET", "/api/course-map")
        self.assertEqual(status, 200)
        self.assertEqual(set(payload), {"built_at", "model", "nodes", "edges"})
        nodes = {node["id"]: node for node in payload["nodes"]}
        self.assertIn("w4t5", nodes)
        self.assertGreater(len(nodes), 30)
        self.assertEqual(len(nodes), len(payload["nodes"]))  # коды заданий не повторяются
        expected = {(node_id, dep) for node_id, node in nodes.items() for dep in node["depends_on"]}
        self.assertEqual({(edge["from"], edge["to"]) for edge in payload["edges"]}, expected)
        for node in payload["nodes"]:
            self.assertEqual(set(node), {"id", "week", "number", "title", "summary", "topics", "depends_on"})
            self.assertTrue(all(dep in nodes and dep != node["id"] for dep in node["depends_on"]))
            self.assertTrue(1 <= node["week"] <= 7 and 1 <= node["number"] <= 5)

    def test_ask_returns_the_answer_object(self) -> None:
        with patch.object(rag, "complete", scripted(completion())):
            status, answer = self.call("POST", "/api/ask", json.dumps({"question": QUESTION}).encode("utf-8"),
                                       {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertEqual(answer["answered_by"], "local")
        self.assertEqual(answer["sources"][0]["quote"], PORT_LINE)
        self.assertIsInstance(answer["took_ms"], int)

    def test_bad_requests_are_400_with_a_reason(self) -> None:
        cases = [b"", b"{bad", json.dumps({"question": "а"}).encode("utf-8"),
                 json.dumps({"question": "x" * 1001}).encode("utf-8"), json.dumps({"ask": QUESTION}).encode("utf-8")]
        for body in cases:
            with self.subTest(body=body[:30]):
                status, payload = self.call("POST", "/api/ask", body, {"Content-Type": "application/json"})
                self.assertEqual(status, 400)
                self.assertIn("error", payload)

    def test_unknown_paths_are_404(self) -> None:
        self.assertEqual(self.call("GET", "/nothing")[0], 404)
        self.assertEqual(self.call("POST", "/api/other", b"{}")[0], 404)

    def test_dead_models_give_503_and_not_an_empty_answer(self) -> None:
        with patch.object(rag, "complete", scripted(LlmError("нет сети"))):
            status, payload = self.call("POST", "/api/ask", json.dumps({"question": QUESTION}).encode("utf-8"),
                                        {"Content-Type": "application/json"})
        self.assertEqual(status, 503)
        self.assertIn("error", payload)

    def test_internal_error_is_a_json_500(self) -> None:
        with patch.object(self.route.assistant, "ask", side_effect=RuntimeError("сломалось")), \
                contextlib.redirect_stderr(io.StringIO()):  # трассировка внутренней ошибки — в журнал, не в вывод тестов
            status, payload = self.call("POST", "/api/ask", json.dumps({"question": QUESTION}).encode("utf-8"),
                                        {"Content-Type": "application/json"})
        self.assertEqual((status, payload), (500, {"error": "Внутренняя ошибка сервиса"}))

    def test_crash_inside_the_pipeline_does_not_kill_the_server(self) -> None:
        with patch.object(self.route.assistant, "ask", side_effect=RuntimeError("сломалось")), \
                contextlib.redirect_stderr(io.StringIO()):
            self.call("POST", "/api/ask", json.dumps({"question": QUESTION}).encode("utf-8"),
                      {"Content-Type": "application/json"})
        self.assertEqual(self.call("GET", "/api/health")[0], 200)

    def test_agent_endpoints_follow_the_contract(self) -> None:
        json_type = "application/json"
        device = {"Content-Type": json_type, "X-Client-Id": "test-device-001"}
        status, tools = self.call("GET", "/api/tools")
        self.assertEqual((status, len(tools["tools"])), (200, 15))  # 10 операций сервиса + 5 инструментов наблюдателя
        self.assertEqual(self.call("GET", "/api/notes")[0], 400)  # без заголовка устройства
        self.assertEqual(self.call("GET", "/api/notes", headers=device), (200, {"notes": [], "total": 0}))

        # Заглушка модели: «сохрани» → заявка на заметку, выполнение только после подтверждения.
        status, asked = self.call("POST", "/api/chat", json.dumps({"message": "Сохрани в заметку про порты"}).encode(), device)
        self.assertEqual((status, asked["status"], asked["pending"]["tool"], asked["pending"]["id"][:2]),
                         (200, "confirm", "create_note", "p-"))
        self.assertEqual(self.call("GET", "/api/notes", headers=device)[1]["total"], 0)
        decision = {"conversation_id": asked["conversation_id"], "pending_id": asked["pending"]["id"], "accept": True}
        status, done = self.call("POST", "/api/chat/confirm", json.dumps(decision).encode(), device)
        self.assertEqual((status, done["status"], done["tool_log"][0]["outcome"]), (200, "answer", "ok"))
        self.assertEqual(self.call("GET", "/api/notes", headers=device)[1]["total"], 1)
        self.assertEqual(self.call("POST", "/api/chat/confirm", json.dumps(decision).encode(), device)[0], 404)  # одноразовая

        status, listed = self.call("POST", "/api/chat", json.dumps(
            {"message": "Сколько у меня заметок?", "conversation_id": asked["conversation_id"]}).encode(), device)
        self.assertEqual((status, listed["status"], listed["tool_log"][0]["tool"], listed["sources"]),
                         (200, "answer", "list_notes", []))
        # Чужое устройство не видит диалог; неизвестный диалог — 404; плохие запросы — 400.
        stranger = {"Content-Type": json_type, "X-Client-Id": "test-device-002"}
        replay = json.dumps({"message": "ещё раз", "conversation_id": asked["conversation_id"]}).encode()
        self.assertEqual(self.call("POST", "/api/chat", replay, stranger)[0], 404)
        self.assertEqual(self.call("POST", "/api/chat", replay, device)[0], 200)
        self.assertEqual(self.call("POST", "/api/chat", b"{bad", device)[0], 400)
        self.assertEqual(self.call("POST", "/api/chat", json.dumps({"message": "а"}).encode(), device)[0], 400)
        self.assertEqual(self.call("POST", "/api/chat", b"{}", {"Content-Type": json_type})[0], 400)
        self.assertEqual(self.call("POST", "/api/chat/confirm", b"{}", device)[0], 400)


class ContractDriftTest(unittest.TestCase):
    """Без парсера YAML: проверяет, что каждое поле ответа и каждое значение перечисления есть в спецификации."""

    SPEC = (BACKEND_DIR.parent / "openapi" / "openapi.yaml").read_text(encoding="utf-8")

    def test_answer_fields_are_described_in_the_contract(self) -> None:
        sample = Answer(QUESTION, "ответ", True, [], "local", "m", 1, ["причина"], True,
                        Retrieval("bm25", 0.0, [], True), 5).to_dict()
        for name in (*sample, *sample["retrieval"]):
            with self.subTest(field=name):
                self.assertRegex(self.SPEC, rf"(?m)^\s+{name}:\s*$", f"поля {name} нет в openapi.yaml")

    def test_course_map_fields_are_described_in_the_contract(self) -> None:
        for name in ("built_at", "nodes", "edges", "week", "number", "topics", "depends_on", "from", "to"):
            with self.subTest(field=name):
                self.assertRegex(self.SPEC, rf"(?m)^\s+{name}:\s*$", f"поля {name} нет в openapi.yaml")
        self.assertIn("CourseMap:", self.SPEC)
        self.assertIn("/api/course-map:", self.SPEC)

    def test_enum_values_match_the_contract(self) -> None:
        self.assertIn("enum: [rules, local, cloud, cache]", self.SPEC)
        self.assertIn("enum: [model, rule, cache]", self.SPEC)
        self.assertIn("enum: [vector+bm25, bm25]", self.SPEC)
        self.assertEqual(api.MIN_QUESTION, 3)
        self.assertEqual(api.MAX_QUESTION, 1000)
        self.assertIn("minLength: 3", self.SPEC)
        self.assertIn("maxLength: 1000", self.SPEC)

    def test_health_fields_are_described_in_the_contract(self) -> None:
        health = make_assistant().health()
        for name in (*health, *health["local"], *health["index"]):
            with self.subTest(field=name):
                self.assertRegex(self.SPEC, rf"(?m)^\s+{name}:\s*$", f"поля {name} нет в openapi.yaml")

    def test_agent_fields_are_described_in_the_contract(self) -> None:
        fields = ("conversation_id", "status", "reply", "sources", "tool_log", "pending", "model", "took_ms", "steps",
                  "tool", "arguments", "outcome", "summary", "id", "title", "text", "tags", "created_at",
                  "updated_at", "notes", "total", "name", "description", "mutating", "parameters")
        for name in fields:
            with self.subTest(field=name):
                self.assertRegex(self.SPEC, rf"(?m)^\s+{name}:\s*$", f"поля {name} нет в openapi.yaml")
        self.assertIn("enum: [answer, clarify, confirm]", self.SPEC)
        self.assertIn("enum: [ok, error, pending, rejected]", self.SPEC)
        self.assertIn("name: X-Client-Id", self.SPEC)
        # Границы идентификатора устройства в коде и в контракте совпадают.
        self.assertIn(f'pattern: "{api.CLIENT_ID.pattern}"', self.SPEC)


if __name__ == "__main__":
    unittest.main()
