"""Кэш, лимиты, очереди к моделям и повторы: всё проверяется на заглушках, без сети."""

from __future__ import annotations

import json
import http.server
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import api  # noqa: E402
import resilience  # noqa: E402
import rag  # noqa: E402
from agent import CACHEABLE_TOOLS, build_agent, tools_for  # noqa: E402
from cache import AnswerCache, cache_key  # noqa: E402
from gigachat_client import GigaChatClient, GigaChatError, default_ca_cert_files  # noqa: E402
from limits import Limiter  # noqa: E402
from llm import LlmError  # noqa: E402
from resilience import BusyError, Gate, is_transient, retry_transient  # noqa: E402
from test_agent import DEVICE, Scripted, call, make_agent, say  # noqa: E402
from test_backend import completion, make_assistant, scripted, settings  # noqa: E402


class CacheTest(unittest.TestCase):
    def test_lru_ttl_and_off_switch(self) -> None:
        cache: AnswerCache[int] = AnswerCache(2, ttl=60)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        self.assertEqual((cache.get("a"), cache.get("b"), cache.get("c")), (None, 2, 3))  # «a» вытеснен как самый старый
        expired: AnswerCache[int] = AnswerCache(2, ttl=-1)
        expired.put("a", 1)
        self.assertIsNone(expired.get("a"))
        off: AnswerCache[int] = AnswerCache(2, 60, enabled=False)
        off.put("a", 1)
        self.assertIsNone(off.get("a"))

    def test_keys_ignore_case_and_punctuation(self) -> None:
        self.assertEqual(cache_key("ask", "Какая тема задания W3T1?"), cache_key("ask", "какая тема задания w3t1"))
        self.assertNotEqual(cache_key("ask", "тема w3t1"), cache_key("ask", "тема w4t1"))


class LimiterTest(unittest.TestCase):
    def test_device_limit_is_a_sliding_window_of_an_hour(self) -> None:
        limiter = Limiter(per_hour=2, daily_tokens=10**9)
        self.assertEqual(limiter.device_wait("dev", now=0), 0)
        self.assertEqual(limiter.device_wait("dev", now=10), 0)
        self.assertGreater(limiter.device_wait("dev", now=20), 0)
        self.assertEqual(limiter.device_wait("dev", now=3600), 0)  # первое окно истекло
        self.assertEqual(limiter.device_wait("other", now=20), 0)  # чужое устройство не считается
        self.assertEqual(Limiter(0, 10**9).device_wait("dev", now=20), 0)  # 0 — лимит выключен

    def test_daily_budget_resets_at_midnight_and_explains_itself(self) -> None:
        limiter = Limiter(0, daily_tokens=1000)
        limiter.add_tokens("GigaChat", 600)
        self.assertIsNone(limiter.budget_message())
        limiter.add_tokens("GigaChat", 600)
        message = limiter.budget_message()
        self.assertIsNotNone(message)
        assert message is not None
        self.assertIn("00:00", message)
        self.assertAlmostEqual(limiter.used_fraction(), 1.2)


class GateTest(unittest.TestCase):
    def setUp(self) -> None:
        resilience.GATES.clear()

    def tearDown(self) -> None:
        resilience.GATES.clear()

    def test_overflow_is_rejected_after_bounded_wait_and_counted(self) -> None:
        gate = Gate("test", parallel=1, wait=0.05)
        resilience.GATES["gigachat"] = gate
        with gate:
            errors: list[BaseException] = []

            def worker() -> None:
                try:
                    with resilience.gate("gigachat"):
                        errors.append(AssertionError("не должен был пройти"))
                except BusyError as exc:
                    errors.append(exc)

            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()
        self.assertIsInstance(errors[0], BusyError)
        self.assertIn("занят", str(errors[0]))
        with resilience.gate("gigachat"):
            pass  # семафор освобождён — следующий проходит
        with resilience.gate("ollama"):
            pass  # без configure() очередь не ограничивает

    def test_transient_errors_are_retried_once_and_stable_are_not(self) -> None:
        attempts: list[int] = []

        def flaky() -> int:
            attempts.append(1)
            if len(attempts) == 1:
                raise GigaChatError("HTTP 503 Service Unavailable")
            return 7

        self.assertEqual(retry_transient(flaky, pause=0), 7)
        self.assertEqual(len(attempts), 2)
        attempts.clear()

        def broken() -> int:
            attempts.append(1)
            raise GigaChatError("HTTP 422 Unprocessable Entity")

        with self.assertRaises(GigaChatError):
            retry_transient(broken, pause=0)
        self.assertEqual(len(attempts), 1)


class TimeoutTest(unittest.TestCase):
    def test_slow_cloud_body_becomes_a_transient_error_instead_of_a_raw_timeout(self) -> None:
        class Slow(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # заголовки сразу, тело — позже таймаута клиента
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.flush()
                time.sleep(1.5)
                self.wfile.write(b"{}")

            def log_message(self, *args: object) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        client = GigaChatClient(credentials="x", scope="GigaChat_API_PERS", timeout=0.5,
                                ca_cert_files=default_ca_cert_files(), token_cache_file=None)
        with self.assertRaises(GigaChatError) as caught:
            client._request(f"http://127.0.0.1:{server.server_address[1]}/slow", "POST", {})
        self.assertIn("таймаут", str(caught.exception))
        self.assertTrue(is_transient(caught.exception))


class IntentTest(unittest.TestCase):
    def test_tools_follow_the_intent_of_the_message(self) -> None:
        self.assertEqual(tools_for("Какая тема задания w3t1?"),
                         ["search_course", "list_tasks", "get_task", "count_fragments"])
        self.assertIn("create_note", tools_for("Сохрани заметку про порты w4t5"))
        self.assertIn("service_summary", tools_for("Сколько стоил последний час?"))
        self.assertIn("error_rate", tools_for("Как состояние сервиса?"))
        self.assertNotIn("list_notes", tools_for("Как состояние сервиса?"))
        self.assertTrue({"create_note", "update_note", "delete_note"}.isdisjoint(CACHEABLE_TOOLS))


class AgentReliabilityTest(unittest.TestCase):
    def test_repeated_first_turn_is_served_from_cache_for_another_device(self) -> None:
        model = Scripted(call("list_tasks", week=4), say("В неделе 4 пять заданий."))
        agent = make_agent(model, cache=AnswerCache(10, 60))
        first = agent.chat(DEVICE, "Какие задания в неделе 4?")
        self.assertEqual(first["status"], "answer")
        self.assertEqual((first["answered_by"], first["model"]), ("model", "scripted"))
        self.assertEqual(len(model.seen), 2)
        again = agent.chat("device-b", "какие задания в неделе 4")
        self.assertEqual((again["answered_by"], again["model"], again["took_ms"] < 50), ("cache", "", True))
        self.assertEqual(again["reply"], first["reply"])
        self.assertEqual(len(model.seen), 2)  # модель не вызывалась
        self.assertIsNotNone(again["conversation_id"])  # диалог заведён — продолжение будет с историей

    def test_writes_and_clarifications_are_never_cached(self) -> None:
        model = Scripted(call("create_note", title="Порты", text="8799"))
        agent = make_agent(model, cache=AnswerCache(10, 60))
        asked = agent.chat(DEVICE, "Сохрани заметку с портом трекера")
        self.assertEqual(asked["status"], "confirm")
        self.assertEqual(agent.chat("device-b", "Сохрани заметку с портом трекера")["answered_by"], "model")

    def test_model_failure_midway_returns_what_was_done(self) -> None:
        agent = make_agent(Scripted(call("list_tasks", week=4), LlmError("облако молчит")))
        result = agent.chat(DEVICE, "Какие задания в неделе 4?")
        self.assertIn("Модель перестала отвечать", result["reply"])
        self.assertIn("list_tasks", result["reply"])
        self.assertEqual(len(result["tool_log"]), 1)

    def test_turn_deadline_stops_the_turn_with_an_honest_answer(self) -> None:
        model = Scripted(call("list_tasks", week=4), say("Готово."))
        agent = make_agent(model, turn_deadline=-1)
        result = agent.chat(DEVICE, "Какие задания в неделе 4?")
        self.assertIn("превышено время", result["reply"])
        self.assertEqual(len(model.seen), 0)  # модель не вызывалась: лимит времени уже истёк

    def test_schemas_shrink_to_the_intent(self) -> None:
        model = Scripted(say("Пять заданий."))
        make_agent(model, tools_by_intent=True).chat(DEVICE, "Какая тема задания w3t1?")
        names = {item["name"] for item in model.schemas[0]}
        self.assertEqual(names, {"search_course", "list_tasks", "get_task", "count_fragments", "ask_user"})
        model = Scripted(say("Пять заданий."))
        make_agent(model, tools_by_intent=True).chat(DEVICE, "Сохрани заметку про порты")
        self.assertIn("create_note", {item["name"] for item in model.schemas[0]})
        model = Scripted(say("Пять заданий."))
        make_agent(model, tools_by_intent=False).chat(DEVICE, "Какая тема задания w3t1?")
        self.assertEqual(len(model.schemas[0]), 10)  # все 9 инструментов сервиса плюс ask_user


class ApiLimitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.assistant = make_assistant()
        cls.agent = build_agent(replace(settings(), notes_file=Path(tempfile.mkdtemp()) / "notes.json"), cls.assistant)

    def start(self, limiter: Limiter | None = None, cache: AnswerCache[Any] | None = None) -> ThreadingHTTPServer:
        route = api.Route(self.assistant, self.agent, self.agent.notes, settings().openapi_file, quiet=True, cache=cache,
                          limiter=limiter)
        server = ThreadingHTTPServer(("127.0.0.1", 0), api.make_handler(route))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def call(self, server: ThreadingHTTPServer, path: str, body: dict[str, Any] | None = None,
             headers: dict[str, str] | None = None) -> tuple[int, Any, dict[str, str]]:
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}{path}",
                                         data=None if body is None else json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.status, json.loads(response.read().decode("utf-8")), dict(response.headers)
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8")), dict(exc.headers)

    def test_device_limit_gives_429_with_a_clear_message(self) -> None:
        server = self.start(Limiter(per_hour=1, daily_tokens=10**9))
        body = {"message": "Привет"}
        status, _, _ = self.call(server, "/api/chat", body, {"X-Client-Id": "device-0001"})
        self.assertEqual(status, 200)
        status, payload, _ = self.call(server, "/api/chat", body, {"X-Client-Id": "device-0001"})
        self.assertEqual(status, 429)
        self.assertIn("Лимит 1 запросов в час", payload["error"])
        status, _, _ = self.call(server, "/api/chat", body, {"X-Client-Id": "device-0002"})
        self.assertEqual(status, 200)  # лимит на устройство, не на всех

    def test_daily_budget_gives_429_before_any_model_call(self) -> None:
        limiter = Limiter(0, daily_tokens=100)
        limiter.add_tokens("GigaChat", 150)
        server = self.start(limiter)
        with patch.object(rag, "complete", scripted(completion())) as model:
            status, payload, _ = self.call(server, "/api/ask", {"question": "какой порт у трекера"})
        self.assertEqual(status, 429)
        self.assertIn("бюджет", payload["error"])
        self.assertEqual(model.calls, 0)

    def test_ask_answers_are_cached_and_marked(self) -> None:
        server = self.start(cache=AnswerCache(10, 60))
        question = {"question": "Какой порт у трекера?"}
        with patch.object(rag, "complete", scripted(completion())) as model:
            status, first, headers = self.call(server, "/api/ask", question)
            self.assertEqual((status, headers.get("X-Cache")), (200, "miss"))
            status, second, headers = self.call(server, "/api/ask", {"question": "какой порт у трекера"})
        self.assertEqual((status, headers.get("X-Cache")), (200, "hit"))
        self.assertEqual(first, second)
        self.assertEqual(model.calls, 1)

    def test_busy_queue_gives_503_instead_of_an_empty_answer(self) -> None:
        server = self.start()
        with patch.object(self.assistant, "ask", side_effect=BusyError("сервер занят")):
            status, payload, _ = self.call(server, "/api/ask", {"question": "какой порт у трекера"})
        self.assertEqual(status, 503)
        self.assertIn("занят", payload["error"])
        # Очередь к облаку переполнена на первом шаге диалога — пользователь получает 503, а не пустой ответ.
        with patch.object(self.agent.model, "reply", side_effect=LlmError("очередь к облаку переполнена")):
            status, payload, _ = self.call(server, "/api/chat", {"message": "Какие задания в неделе 4?"},
                                           {"X-Client-Id": "device-0001"})
        self.assertEqual(status, 503)
        self.assertIn("не ответила", payload["error"])


if __name__ == "__main__":
    unittest.main()
