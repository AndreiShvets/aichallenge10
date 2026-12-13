"""Проверка RAG без обращения к модели: схема, перезапросы, бюджет контекста, сверка цитат.

Модель подменяется заглушкой с заранее заданными ответами по попыткам.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import unittest
from dataclasses import dataclass
from unittest.mock import patch

import llm
import rag
import rag_run
from llm import Backend, Completion, LlmError
from retrieval import Chunk
from veai_client import VeaiError
from verify import Quote, verify_quote


def chunk(chunk_id: str, text: str, source: str = "doc.md") -> Chunk:
    return Chunk(chunk_id, source, "Раздел", text, [])


FIRST = chunk("a:1", "Сервер chain слушает порт 8765.")
SECOND = chunk("b:2", "Планировщик сохраняет результаты в JSON.")
CHUNKS = [FIRST, SECOND]
BACKEND = Backend("ollama", "stub")
QUESTION = "Какой порт у chain?"


def good() -> str:
    return json.dumps({"found": True, "answer": "8765",
                       "sources": [{"n": 1, "quote": "порт 8765"}]}, ensure_ascii=False)


def with_sources(*sources: dict[str, object]) -> str:
    return json.dumps({"found": True, "answer": "8765", "sources": list(sources)}, ensure_ascii=False)


@dataclass
class Script:
    """Ответы модели по попыткам; последний повторяется, если попыток оказалось больше."""

    texts: tuple[str | tuple[str, str] | Exception, ...]
    calls: int = 0

    def complete(self, prompt: str) -> Completion:
        item = self.texts[min(self.calls, len(self.texts) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        text, finish = item if isinstance(item, tuple) else (item, "stop")
        return Completion(text=text, prompt_tokens=100, completion_tokens=20, seconds=1.0, finish_reason=finish)


def run(script: Script, prompts: list[str] | None = None, max_retries: int = 2) -> rag.RagAnswer:
    def complete(backend: Backend, prompt: str, schema: object) -> Completion:
        if prompts is not None:
            prompts.append(prompt)
        return script.complete(prompt)

    with patch.object(rag, "complete", complete):
        return rag.ask(BACKEND, QUESTION, [rag.Fitted(item) for item in CHUNKS], max_retries)


class RagTest(unittest.TestCase):
    def test_valid_answer_has_no_retries(self) -> None:
        answer = run(Script((good(),)))
        self.assertTrue(answer.valid)
        self.assertEqual(answer.retries, 0)
        self.assertEqual(answer.text, "8765")
        self.assertTrue(answer.quotes[0].verified)
        self.assertFalse(answer.format_failed)

    def test_empty_sources_triggers_retry_until_fixed(self) -> None:
        answer = run(Script((with_sources(), good())))
        self.assertTrue(answer.valid)
        self.assertEqual(answer.retries, 1)
        self.assertEqual(answer.attempts, 2)
        self.assertIn("sources пуст", answer.attempt_log[0]["errors"][0])

    def test_retry_appends_errors_and_keeps_prompt_start(self) -> None:
        prompts: list[str] = []
        run(Script((with_sources(), good())), prompts)
        self.assertEqual(len(prompts), 2)
        self.assertTrue(prompts[1].startswith(prompts[0]))
        self.assertIn("не прошла проверку", prompts[1])
        # Вопрос в конце: при превышении окна Ollama отбрасывает начало промпта.
        self.assertTrue(prompts[0].rstrip().endswith(f"Вопрос: {QUESTION}"))

    def test_broken_answer_stops_when_model_repeats_itself(self) -> None:
        answer = run(Script(("это не JSON",)))
        self.assertTrue(answer.format_failed)
        # Вторая попытка вернула тот же текст — третья была бы пустой тратой времени.
        self.assertEqual(answer.attempts, 2)
        self.assertTrue(answer.attempt_log[-1]["repeated"])
        self.assertEqual(answer.text, "")

    def test_changing_broken_answers_use_all_attempts(self) -> None:
        answer = run(Script(("[1, 2]", '{"found": "yes"}', "мусор")))
        self.assertTrue(answer.format_failed)
        self.assertEqual(answer.attempts, 3)
        self.assertEqual(len(answer.errors), 1)

    def test_out_of_range_fragment_number_is_blocking(self) -> None:
        wrong = with_sources({"n": 9, "quote": "порт 8765"})
        answer = run(Script((wrong,)))
        self.assertTrue(answer.format_failed)
        self.assertIn("номером фрагмента от 1 до 2", answer.errors[0])

    def test_fragment_number_as_digit_string_is_accepted_but_bool_is_not(self) -> None:
        self.assertTrue(run(Script((with_sources({"n": "1", "quote": "порт 8765"}),))).valid)
        self.assertTrue(run(Script((with_sources({"n": True, "quote": "порт 8765"}),))).format_failed)

    def test_quote_is_bound_to_the_named_fragment(self) -> None:
        # Цитата из первого фрагмента не засчитывается за второй, даже если номер близок.
        misplaced = with_sources({"n": 2, "quote": "порт 8765"})
        answer = run(Script((misplaced,)))
        self.assertEqual(answer.quotes[0].chunk_id, "b:2")
        self.assertFalse(answer.quotes[0].verified)

    def test_hit_token_limit_is_not_retried(self) -> None:
        truncated = ('{"found": true, "answer": "8765", "sources": [{"chunk_id": "a:1", "quote": "порт 87', "length")
        answer = run(Script((truncated,)), max_retries=2)
        self.assertTrue(answer.format_failed)
        self.assertEqual(answer.attempts, 1, "тот же лимит дал бы тот же обрыв")
        self.assertIn("оборван по лимиту", answer.errors[0])
        self.assertTrue(answer.attempt_log[0]["hit_limit"])

    def test_fragments_are_numbered_and_ids_stay_out_of_the_prompt(self) -> None:
        self.assertEqual(rag.fragment_header(CHUNKS[0], 1), "[1] Источник: doc.md | раздел: Раздел")
        prompt = rag.build_answer_prompt(QUESTION, [rag.Fitted(item) for item in CHUNKS])
        self.assertIn("[1] Источник: doc.md", prompt)
        self.assertIn("[2] Источник: doc.md", prompt)
        self.assertIn('"sources": [{"n": 1, "quote": "..."}]', prompt)
        # Составной идентификатор модели не показываем: она его копирует с ошибками.
        self.assertNotIn("a:1", prompt)
        self.assertNotIn("chunk_id", prompt)
        answer = run(Script((good(),)))
        self.assertEqual(answer.quotes[0].chunk_id, "a:1", "идентификатор восстановлен по номеру")
        self.assertEqual(answer.quotes[0].source, "doc.md")

    def test_model_error_is_reported_not_raised(self) -> None:
        answer = run(Script((LlmError("нет связи с Ollama"),)))
        self.assertTrue(answer.format_failed)
        self.assertEqual(answer.errors, ["нет связи с Ollama"])
        # Сбой связи может быть временным, поэтому повторяем до исчерпания попыток.
        self.assertEqual(answer.attempts, 3)

    def test_paraphrased_quote_is_accepted_with_flag(self) -> None:
        paraphrase = with_sources({"n": 1, "quote": "chain работает на 8765"})
        answer = run(Script((paraphrase,)))
        self.assertTrue(answer.valid)
        self.assertFalse(answer.format_failed)
        self.assertFalse(answer.quotes[0].verified)
        self.assertEqual(answer.retries, 1)

    def test_soft_errors_only_still_use_every_attempt(self) -> None:
        answer = run(Script((with_sources(),
                            with_sources({"n": 1, "quote": "другой текст"}),
                            with_sources({"n": 1, "quote": "ещё другой"}))))
        self.assertEqual(answer.retries, 2)
        self.assertTrue(answer.valid)
        self.assertFalse(answer.format_failed)

    def test_found_false_is_refusal_without_sources(self) -> None:
        answer = run(Script((json.dumps({"found": False, "answer": "", "sources": []}),)))
        self.assertTrue(answer.refused)
        self.assertEqual(answer.text, rag.DONT_KNOW_REPLY)
        self.assertTrue(answer.valid)
        self.assertEqual(answer.retries, 0)

    def test_found_true_with_empty_answer_is_blocking(self) -> None:
        answer = run(Script((json.dumps({"found": True, "answer": "", "sources": [
            {"n": 1, "quote": "порт 8765"}]}),)))
        self.assertTrue(answer.format_failed)
        self.assertIn("answer пуст", answer.errors[0])

    def test_markdown_fence_is_removed(self) -> None:
        answer = run(Script(("```json\n" + good() + "\n```",)))
        self.assertTrue(answer.valid)

    def test_totals_sum_all_attempts(self) -> None:
        answer = run(Script((with_sources(), good())))
        self.assertEqual(answer.prompt_tokens, 200)
        self.assertEqual(answer.uncached_prompt_tokens, 200)
        self.assertEqual(answer.completion_tokens, 40)
        self.assertEqual(answer.cached_prompt_tokens, 0)
        self.assertIn("sources", answer.attempt_log[0]["raw"], "сырой ответ попытки сохраняется для разбора")


class TokenAccountingTest(unittest.TestCase):
    """GigaChat и Ollama отдают вход по-разному: в отчёте должна быть одна семантика."""

    def test_cloud_counts_cached_prefix_inside_full_prompt(self) -> None:
        class FakeGigaChat:
            def chat_messages(self, token: str, body: dict[str, object]) -> dict[str, object]:
                return {"choices": [{"message": {"content": "да"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "precached_prompt_tokens": 90}}

        result = llm.complete(Backend("gigachat", "GigaChat", gigachat=FakeGigaChat(), token="t"),  # type: ignore[arg-type]
                             "вопрос", None)
        self.assertEqual(result.prompt_tokens, 100, "полный промпт, а не только то, что обработано заново")
        self.assertEqual(result.cached_prompt_tokens, 90)
        self.assertEqual(result.uncached_prompt_tokens, 10)
        self.assertFalse(result.schema_enforced)

    def test_cloud_asks_for_json_object_with_schema_only(self) -> None:
        bodies: list[dict[str, object]] = []

        class FakeGigaChat:
            def chat_messages(self, token: str, body: dict[str, object]) -> dict[str, object]:
                bodies.append(dict(body))
                return {"choices": [{"message": {"content": "{}"}}], "usage": {}}

        backend = Backend("gigachat", "GigaChat", gigachat=FakeGigaChat(), token="t", max_tokens=300)  # type: ignore[arg-type]
        llm.complete(backend, "вопрос", None)
        llm.complete(backend, "вопрос", {"type": "object"})
        self.assertNotIn("response_format", bodies[0], "гейт просит свободный текст")
        self.assertEqual(bodies[1]["response_format"], {"type": "json_object"})
        self.assertEqual(bodies[1]["max_tokens"], 300)

    def test_veai_schema_is_closed_for_strict_mode_and_temperature_is_zero(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeVeai:
            def chat(self, model: str, prompt: str, max_tokens: int | None = None, stop: list[str] | None = None,
                     json_schema: dict[str, object] | None = None, reasoning_effort: str | None = None,
                     temperature: float | None = None) -> dict[str, object]:
                calls.append(dict(max_tokens=max_tokens, json_schema=json_schema, temperature=temperature))
                return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 900, "completion_tokens": 40,
                                  "prompt_tokens_details": {"cached_tokens": 600}}}

        backend = Backend("veai", "OpenAI/gpt-6.1-terra", veai=FakeVeai(), max_tokens=300)  # type: ignore[arg-type]
        with_schema = llm.complete(backend, "вопрос", rag.ANSWER_SCHEMA)
        gate = llm.complete(backend, "вопрос", None)
        sent = calls[0]["json_schema"]
        assert isinstance(sent, dict)
        self.assertIs(sent["additionalProperties"], False, "строгий режим OpenAI требует закрытых объектов")
        self.assertIs(sent["properties"]["sources"]["items"]["additionalProperties"], False)
        self.assertNotIn("additionalProperties", sent["properties"]["sources"], "массив — не объект, флаг к нему не относится")
        self.assertEqual(calls[0]["temperature"], 0)
        self.assertEqual(calls[0]["max_tokens"], 300)
        self.assertIsNone(calls[1]["json_schema"], "гейт — свободный текст, без response_format")
        self.assertTrue(with_schema.schema_enforced, "шлюз ограничивает вывод схемой")
        self.assertFalse(gate.schema_enforced)
        self.assertEqual(with_schema.prompt_tokens, 900)
        self.assertEqual(with_schema.cached_prompt_tokens, 600)
        self.assertEqual(with_schema.uncached_prompt_tokens, 300)
        self.assertNotIn("additionalProperties", rag.ANSWER_SCHEMA, "исходная схема не изменяется")

    def test_closed_schema_closes_every_object_and_leaves_the_original_alone(self) -> None:
        inner = {"type": "object", "properties": {"c": {"type": "string"}}}
        middle = {"type": "object", "properties": {"b": inner}}
        item = {"type": "object", "properties": {"e": {"type": "integer"}}}
        schema = {"type": "object", "properties": {"a": middle, "d": {"type": "array", "items": item}}}
        closed = llm.closed_schema(schema)
        self.assertIs(closed["additionalProperties"], False)
        self.assertIs(closed["properties"]["a"]["additionalProperties"], False)
        self.assertIs(closed["properties"]["a"]["properties"]["b"]["additionalProperties"], False)
        self.assertNotIn("additionalProperties", closed["properties"]["a"]["properties"]["b"]["properties"]["c"],
                         "строка — не объект")
        self.assertIs(closed["properties"]["d"]["items"]["additionalProperties"], False)
        self.assertNotIn("additionalProperties", schema)
        self.assertNotIn("additionalProperties", inner)

    def test_veai_failure_becomes_llm_error(self) -> None:
        class BrokenVeai:
            def chat(self, *args: object, **kwargs: object) -> dict[str, object]:
                raise VeaiError("HTTP 502 при запросе: No provider is currently available")

        with self.assertRaises(llm.LlmError):
            llm.complete(Backend("veai", "OpenAI/gpt-6.1-terra", veai=BrokenVeai()), "вопрос", None)  # type: ignore[arg-type]

    def test_truncation_flag_depends_on_window(self) -> None:
        long_chunks = [chunk(f"c:{index}", "текст " * 400) for index in range(5)]
        with patch.object(rag, "complete", lambda *args: Completion(text=good())):
            wide = rag.ask(Backend("ollama", "stub", num_ctx=32768, max_tokens=700), QUESTION,
                           [rag.Fitted(item) for item in long_chunks])
            narrow = rag.ask(Backend("ollama", "stub", num_ctx=2048, max_tokens=700), QUESTION,
                             [rag.Fitted(item) for item in long_chunks])
            cloud = rag.ask(Backend("gigachat", "GigaChat", num_ctx=0), QUESTION,
                            [rag.Fitted(item) for item in long_chunks])
        self.assertFalse(wide.truncated)
        self.assertTrue(narrow.truncated)
        self.assertFalse(cloud.truncated, "у облака окна Ollama нет — обрезки быть не может")
        self.assertGreater(wide.prompt_tokens_est, 2048 - 700)


class ContextBudgetTest(unittest.TestCase):
    def test_full_keeps_everything(self) -> None:
        fitted = rag.fit_context(CHUNKS, None)
        self.assertEqual([item.chunk for item in fitted], CHUNKS)
        self.assertTrue(all(not item.cut for item in fitted))

    def test_budget_counts_fragments_only(self) -> None:
        chunks = [chunk("a:1", "Первый. " * 200), chunk("b:2", "Второй. " * 200), chunk("c:3", "Третий. " * 200)]
        fitted = rag.fit_context(chunks, 400)
        self.assertEqual(len(fitted), 1, "остатка бюджета хватает только на часть первого чанка")
        self.assertGreater(fitted[0].cut, 0)
        self.assertTrue(fitted[0].text.endswith("…"))
        self.assertLessEqual(rag.estimate_tokens(rag.build_fragments(fitted)), 402)

    def test_budget_keeps_whole_chunks_that_fit(self) -> None:
        chunks = [chunk("a:1", "короткий текст"), chunk("b:2", "ещё короткий"), chunk("c:3", "третий короткий")]
        fitted = rag.fit_context(chunks, 150)
        self.assertEqual([item.chunk.chunk_id for item in fitted], ["a:1", "b:2", "c:3"])
        self.assertTrue(all(not item.cut for item in fitted))
        fitted = rag.fit_context(chunks, 50)
        self.assertEqual([item.chunk.chunk_id for item in fitted], ["a:1", "b:2"],
                         "третий не влез целиком и слишком мал, чтобы стоить кусочка")

    def test_tiny_budget_keeps_a_piece_of_first_chunk(self) -> None:
        fitted = rag.fit_context(CHUNKS, 20)
        self.assertEqual(len(fitted), 1)
        self.assertGreater(fitted[0].cut, 0)
        self.assertLessEqual(fitted[0].cut, len(FIRST.text))

    def test_estimate_is_conservative_against_measured_ratio(self) -> None:
        # Реальный промпт: 5278 символов дали 1777–1876 токенов; оценка должна быть не меньше.
        self.assertGreaterEqual(rag.estimate_tokens("а" * 5278), 1900)


class QuoteTest(unittest.TestCase):
    def test_verbatim_ignores_case_and_spaces(self) -> None:
        by_id = {FIRST.chunk_id: FIRST}
        self.assertTrue(verify_quote(Quote("doc.md", "", "a:1", "  ПОРТ   8765. "), by_id))
        self.assertFalse(verify_quote(Quote("doc.md", "", "a:1", "порт 8766"), by_id))
        self.assertFalse(verify_quote(Quote("doc.md", "", "zzz", "порт 8765"), by_id))
        self.assertFalse(verify_quote(Quote("doc.md", "", "a:1", "  "), by_id))


class ProgressTest(unittest.TestCase):
    def row(self, kind: str = "question", **changes: object) -> rag_run.Row:
        base = dict(kind=kind, question_id=1, qtype="одиночный", question="вопрос", context_level="full",
                    answer="8765", refused=False, has_sources=True, has_quotes=True, quotes_total=1,
                    quotes_verified=1, answer_matches_quotes=True, fact_in_answer=True, fabricated=None,
                    valid=True, format_ok_first_try=True, format_failed=False, retries=0, attempts=1,
                    seconds=12.4, context_tokens=1900)
        return rag_run.Row(**{**base, **changes})  # type: ignore[arg-type]

    def test_correct_question(self) -> None:
        line = rag_run.progress(self.row())
        self.assertIn("верно", line)
        self.assertIn("ретраев 0", line)
        self.assertIn("формат ок", line)

    def test_refused_question(self) -> None:
        line = rag_run.progress(self.row(refused=True, fact_in_answer=False, has_sources=False, quotes_total=0,
                                         quotes_verified=0))
        self.assertIn("отказ", line)

    def test_fabricated_trap(self) -> None:
        line = rag_run.progress(self.row("trap", fabricated=True, fact_in_answer=None))
        self.assertIn("СОЧИНЕНО", line)

    def test_error_row(self) -> None:
        question = rag_run.Question(2, "question", "вопрос", None, [])
        failed = rag_run.error_row(question, [], "full", 4096, "нет связи")
        self.assertIn("ОШИБКА", rag_run.progress(failed))
        self.assertEqual(rag_run.summarize([failed])["errors"], 1)


class SummaryTest(unittest.TestCase):
    def test_summary_counts_questions_and_traps_separately(self) -> None:
        question = rag_run.Question(1, "question", "вопрос", "doc.md", [["8765"]])
        trap = rag_run.Question(101, "trap", "ловушка", None, [])
        answer = rag.RagAnswer("8765", True, False, [Quote("doc.md", "", "a:1", "порт 8765", True)], True, False, 1, 2,
                               [], [], 100, 20, 0, 9.0, 4.0, 6.0, 500, 480, 500, False)
        refusal = rag.RagAnswer(rag.DONT_KNOW_REPLY, False, True, [], True, False, 0, 1, [], [], 50, 5, 50, 3.0, 3.0, 2.0,
                                500, 480, 500, False)
        no_gate = {"gate_verdict": "off", "gate_raw": "", "gate_seconds": 0.0, "gate_prompt_tokens": 0,
                   "gate_completion_tokens": 0}
        rows = [rag_run.score_row(question, answer, [rag.Fitted(FIRST)], [FIRST], no_gate, "full", 4096),
                rag_run.score_row(trap, refusal, [rag.Fitted(SECOND)], [SECOND], no_gate, "full", 4096)]
        summary = rag_run.summarize(rows)
        self.assertEqual(summary["questions"], 1)
        self.assertEqual(summary["fact_correct"], 1)
        self.assertEqual(summary["fact_correct_with_verified_quote"], 1)
        self.assertEqual(summary["fact_correct_by_type"], {"одиночный": {"correct": 1, "total": 1}})
        self.assertEqual(summary["traps"], 1)
        self.assertEqual(summary["traps_refused"], 1)
        self.assertEqual(summary["traps_fabricated"], 0)
        self.assertEqual(summary["traps_format_failed"], 0)
        self.assertEqual(summary["retried_answers"], 1)
        self.assertEqual(summary["retries_total"], 1)
        self.assertEqual(summary["format_failed"], 0)
        self.assertEqual(summary["answers_generated"], 2)
        self.assertEqual(summary["seconds_median"], 6.0)
        self.assertEqual(summary["seconds_median_questions"], 9.0)
        # Кэш префикса уменьшает расход, но не размер контекста.
        self.assertEqual(summary["prompt_tokens_full"], 150)
        self.assertEqual(summary["prompt_tokens_uncached"], 100)
        self.assertEqual(summary["tokens"], 125)

    def test_fabricated_means_no_refusal_on_trap(self) -> None:
        trap = rag_run.Question(101, "trap", "ловушка", None, [])
        invented = rag.RagAnswer("PostgreSQL", True, False, [], True, False, 0, 1, [], [], 10, 5, 0, 1.0, 1.0, 0.5,
                                 100, 90, 100, False)
        no_gate = {"gate_verdict": "yes", "gate_raw": "да", "gate_seconds": 2.0, "gate_prompt_tokens": 50,
                   "gate_completion_tokens": 1}
        row = rag_run.score_row(trap, invented, [rag.Fitted(SECOND)], [SECOND], no_gate, "full", 4096)
        self.assertTrue(row.fabricated)
        self.assertIsNone(row.fact_in_answer)
        self.assertEqual(row.seconds, 3.0, "время включает гейт")
        self.assertEqual(row.gate_verdict, "yes")

    def test_trap_with_broken_format_is_not_counted_as_fabricated(self) -> None:
        # Ответ не выдан — значит, ничего не сочинили; это провал формата.
        trap = rag_run.Question(101, "trap", "ловушка", None, [])
        broken = rag.RagAnswer("", True, False, [], False, True, 2, 3, ["цитата не найдена"], [], 10, 5, 0, 1.0, 1.0, 0.5,
                               100, 90, 100, False)
        no_gate = {"gate_verdict": "off", "gate_raw": "", "gate_seconds": 0.0, "gate_prompt_tokens": 0,
                   "gate_completion_tokens": 0}
        row = rag_run.score_row(trap, broken, [rag.Fitted(SECOND)], [SECOND], no_gate, "full", 4096)
        self.assertFalse(row.fabricated)
        summary = rag_run.summarize([row])
        self.assertEqual(summary["traps_fabricated"], 0)
        self.assertEqual(summary["traps_format_failed"], 1)
        self.assertEqual(summary["format_failed"], 1)
        self.assertEqual(summary["answers_generated"], 1)

    def test_saved_rows_round_trip_and_recompute_summary(self) -> None:
        # compare пересчитывает сводку из строк: сохранённая строка должна восстановиться в Row целиком.
        trap = rag_run.Question(101, "trap", "ловушка", None, [])
        gate = {"gate_verdict": "no", "gate_raw": "нет", "gate_seconds": 0.4, "gate_prompt_tokens": 500,
                "gate_completion_tokens": 1}
        refusal = rag.RagAnswer(rag.DONT_KNOW_REPLY, False, True, [], True, False, 0, 0, [], [], 0, 0, 0, 0.0, 0.0, 0.0,
                                300, 280, 0, False)
        row = rag_run.score_row(trap, refusal, [rag.Fitted(SECOND)], [SECOND], gate, "full", 4096)
        restored = rag_run.load_rows({"rows": [dataclasses.asdict(row)]})[0]
        self.assertEqual(restored, row)
        summary = rag_run.summarize([restored])
        self.assertEqual(summary["traps_refused"], 1)
        self.assertEqual(summary["answers_generated"], 0, "гейт отсёк — ответ не генерировался")
        self.assertEqual(summary["format_ok_first_try"], 0)
        self.assertEqual(summary["tokens"], 501)


class ArgsTest(unittest.TestCase):
    def test_both_flag_forms_and_lists(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            options = rag_run.parse_args(["--provider=gigachat", "--context", "full,500", "--gate", "--count=3",
                                          "--retries", "1", "--only=traps"])
        self.assertEqual(options.provider, "gigachat")
        self.assertEqual(options.model, "GigaChat")
        self.assertEqual(options.contexts, ("full", "500"))
        self.assertTrue(options.gate)
        self.assertEqual(options.count, 3)
        self.assertEqual(options.retries, 1)
        self.assertEqual(options.only, "traps")

    def test_defaults(self) -> None:
        options = rag_run.parse_args([])
        self.assertEqual((options.provider, options.model, options.contexts, options.gate, options.only),
                         ("ollama", rag_run.DEFAULT_OLLAMA_MODEL, ("full",), False, "all"))

    def test_rejects_bad_input(self) -> None:
        for argv in (["--bogus"], ["--model"], ["--provider", "yandex"], ["--context", "12ab"], ["--only", "nope"],
                     ["--count", "0"], ["--retries", "x"], ["--num-ctx", "-5"], ["positional"]):
            with self.subTest(argv=argv), self.assertRaises(rag_run.AppError):
                rag_run.parse_args(argv)

    def test_cloud_providers_get_their_default_models(self) -> None:
        self.assertEqual(rag_run.parse_args(["--provider", "veai"]).model, "OpenAI/gpt-6.1-terra")
        self.assertEqual(rag_run.parse_args(["--provider", "veai", "--model", "Z.AI/glm-5.3"]).model, "Z.AI/glm-5.3")
        with contextlib.redirect_stderr(io.StringIO()):
            options = rag_run.parse_args(["--provider", "gigachat", "--model", "GigaChat-2-Max", "--context", "full,500"])
        self.assertEqual(options.model, "GigaChat-2-Max")
        self.assertEqual(options.contexts, ("full", "500"))


if __name__ == "__main__":
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main()
