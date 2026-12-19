package com.example.courseassistant.data

import com.example.courseassistant.api.models.ChatResponse
import com.example.courseassistant.api.models.Health
import com.example.courseassistant.api.models.ToolCall
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Проверка мобильного клиента против живого бэкенда: сгенерированный из контракта клиент
 * работает и на JVM, поэтому тот же запрос можно прогнать без телефона.
 * Бэкенд запускается в режиме заглушек; адрес передаётся системным свойством w7t1.baseUrl.
 */
class AssistantRepositoryTest {

    private val repository = AssistantRepository(System.getProperty("w7t1.baseUrl") ?: "http://127.0.0.1:8080")

    @Test
    fun `health разбирается в типы контракта`() = runBlocking {
        val health = repository.health().getOrThrow()

        assertEquals(Health.Status.ok, health.status)
        assertTrue("индекс должен быть загружен: ${health.index.chunks}", health.index.chunks > 0)
    }

    @Test
    fun `ответ на вопрос содержит источник`() = runBlocking {
        val answer = repository.ask("Какой порт слушает сервер chain в w4t5?").getOrThrow()

        assertTrue(answer.found)
        assertTrue(answer.answer.isNotBlank())
        assertTrue(answer.sources.isNotEmpty())
    }

    @Test
    fun `ошибка сервера приходит текстом из контракта`() = runBlocking {
        val problem = repository.ask("а").exceptionOrNull()

        assertTrue("ожидалась Problem.Rejected, получено $problem", problem is Problem.Rejected)
        val rejected = problem as Problem.Rejected
        assertEquals(400, rejected.status)
        assertTrue("текст ошибки должен дойти до пользователя: ${rejected.message}", rejected.message.orEmpty().contains("Вопрос короче"))
    }

    @Test
    fun `нет связи — понятная ошибка, не исключение`() = runBlocking {
        // Порт без сервиса: единственная гарантия — соединение никто не примет за время попытки.
        val unreachable = AssistantRepository("http://127.0.0.1:9").health().exceptionOrNull()

        assertTrue("ожидалась Problem.Unreachable, получено $unreachable", unreachable is Problem.Unreachable)
    }

    private val device = "test-device-001"

    @Test
    fun `диалог с помощником идёт по контракту`() = runBlocking {
        val response = repository.sendMessage(device, "Сколько у меня заметок?", null).getOrThrow()

        assertTrue(response.conversationId.isNotBlank())
        assertEquals(ChatResponse.Status.answer, response.status)
        assertEquals("list_notes", response.toolLog.first().tool)
        assertEquals(ToolCall.Outcome.ok, response.toolLog.first().outcome)
    }

    @Test
    fun `заметки устройства читаются по контракту`() = runBlocking {
        val notes = repository.notes(device).getOrThrow()

        assertTrue(notes.total >= 0)
    }

    @Test
    fun `чужой диалог даёт понятный отказ`() = runBlocking {
        val problem = repository.sendMessage(device, "привет", "нет-такого").exceptionOrNull()

        assertTrue("ожидалась Problem.Rejected, получено $problem", problem is Problem.Rejected)
        assertEquals(404, (problem as Problem.Rejected).status)
    }
}
