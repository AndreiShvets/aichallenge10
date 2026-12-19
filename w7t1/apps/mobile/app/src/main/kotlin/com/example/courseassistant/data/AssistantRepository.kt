package com.example.courseassistant.data

import android.content.Context
import com.example.courseassistant.BuildConfig
import com.example.courseassistant.api.apis.AgentApi
import com.example.courseassistant.api.apis.AssistantApi
import com.example.courseassistant.api.infrastructure.ApiResponse
import com.example.courseassistant.api.infrastructure.ClientError
import com.example.courseassistant.api.infrastructure.ServerError
import com.example.courseassistant.api.infrastructure.Success
import com.example.courseassistant.api.models.Answer
import com.example.courseassistant.api.models.AskRequest
import com.example.courseassistant.api.models.ChatRequest
import com.example.courseassistant.api.models.ChatResponse
import com.example.courseassistant.api.models.ConfirmRequest
import com.example.courseassistant.api.models.Error as ApiError
import com.example.courseassistant.api.models.Health
import com.example.courseassistant.api.models.NotesResponse
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import okhttp3.OkHttpClient
import java.io.IOException
import java.util.concurrent.TimeUnit

/** Почему ответа нет. Это не сбой приложения, а состояние, которое нужно показать пользователю словами. */
sealed class Problem(text: String) : RuntimeException(text) {
    class Rejected(val status: Int, message: String) : Problem("Сервис отклонил запрос (HTTP $status): $message")

    class Unreachable(message: String) : Problem("Сервис недоступен: $message")
}

/**
 * Единственная точка доступа к API. Клиент сгенерирован из openapi/openapi.yaml,
 * поэтому типы запроса и ответа здесь те же, что в веб-приложении.
 */
class AssistantRepository(baseUrl: String = BuildConfig.SERVER_URL) {

    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        // Локальная модель отвечает на процессоре сервера: минута на вопрос — обычное дело.
        .readTimeout(180, TimeUnit.SECONDS)
        .writeTimeout(30, TimeUnit.SECONDS)
        .build()

    private val baseUrl = baseUrl.trimEnd('/')
    private val api = AssistantApi(baseUrl, client)
    private val agent = AgentApi(baseUrl, client)

    suspend fun health(): Result<Health> = request { api.getHealthWithHttpInfo() }

    suspend fun ask(question: String): Result<Answer> = request { api.askWithHttpInfo(AskRequest(question)) }

    /** Реплика в диалоге с помощником; заголовок устройства обязателен по контракту. */
    suspend fun sendMessage(clientId: String, message: String, conversationId: String?): Result<ChatResponse> = request {
        agent.chatWithHttpInfo(clientId, ChatRequest(message = message, conversationId = conversationId))
    }

    /** Ответ на заявку: «да» выполняет изменение, «нет» отменяет. */
    suspend fun decide(clientId: String, conversationId: String, pendingId: String, accept: Boolean): Result<ChatResponse> = request {
        agent.confirmChatWithHttpInfo(clientId, ConfirmRequest(conversationId = conversationId, pendingId = pendingId, accept = accept))
    }

    suspend fun notes(clientId: String): Result<NotesResponse> = request { agent.listNotesWithHttpInfo(clientId, null) }

    // Сгенерированные методы бросают исключение на 4xx/5xx и теряют тело ответа,
    // поэтому берём вариант *WithHttpInfo: он возвращает и статус, и текст {error} от сервера.
    @Suppress("UNCHECKED_CAST")
    private suspend fun <T : Any> request(block: () -> ApiResponse<T?>): Result<T> = withContext(Dispatchers.IO) {
        try {
            when (val response = block()) {
                is Success<*> -> Result.success(response.data as T)
                is ClientError<*> -> Result.failure(Problem.Rejected(response.statusCode, describe(response.body)))
                is ServerError<*> -> Result.failure(Problem.Rejected(response.statusCode, describe(response.body)))
                else -> Result.failure(Problem.Rejected(response.statusCode, "неожиданный ответ сервера"))
            }
        } catch (e: IOException) {
            Result.failure(Problem.Unreachable("${e.message ?: "нет связи"}. Проверьте подключение и адрес сервера ${BuildConfig.SERVER_URL}"))
        }
    }

    /** Тело ошибки — JSON вида {"error": "..."} по контракту; если это не так, показываем как есть. */
    private fun describe(body: Any?): String = when (body) {
        is String -> runCatching { json.decodeFromString(ApiError.serializer(), body) }
            .getOrNull()?.error ?: body.take(200)
        else -> "без пояснений"
    }

    private companion object {
        val json = Json { ignoreUnknownKeys = true }
    }
}

/** Идентификатор устройства: заметки и диалоги привязаны к нему, сервиса аккаунтов нет. */
object DeviceId {
    private val pattern = Regex("^[A-Za-z0-9_-]{8,64}$")

    fun get(context: Context): String {
        val prefs = context.getSharedPreferences("device", Context.MODE_PRIVATE)
        val stored = prefs.getString("id", null)
        if (stored != null && pattern.matches(stored)) {
            return stored
        }
        return java.util.UUID.randomUUID().toString().also { prefs.edit().putString("id", it).apply() }
    }
}
