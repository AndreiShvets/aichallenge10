package com.example.courseassistant.ui

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.courseassistant.api.models.ChatResponse
import com.example.courseassistant.api.models.Health
import com.example.courseassistant.api.models.Note
import com.example.courseassistant.api.models.PendingAction
import com.example.courseassistant.api.models.Source
import com.example.courseassistant.api.models.ToolCall
import com.example.courseassistant.data.AssistantRepository
import com.example.courseassistant.data.Problem
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicLong

enum class Role { USER, ASSISTANT, SYSTEM }

/** Одна запись ленты диалога: реплика пользователя, ответ помощника или сообщение сервиса. */
data class ChatEntry(
    val id: Long,
    val role: Role,
    val text: String,
    val status: String? = null,
    val toolLog: List<ToolCall> = emptyList(),
    val sources: List<Source> = emptyList(),
    val pending: PendingAction? = null,
    val resolved: Boolean = false,
    val meta: String? = null,
)

/** Всё, что видит экран: диалог, состояние сервиса и заметки устройства. */
data class ChatUiState(
    val health: Health? = null,
    val healthProblem: String? = null,
    val entries: List<ChatEntry> = emptyList(),
    val conversationId: String? = null,
    val awaitingReply: Boolean = false,
    val busy: Boolean = false,
    val asked: String = "",
    val notes: List<Note> = emptyList(),
    val notesProblem: String? = null,
)

// После выполнения этих инструментов список заметок устаревает.
private val MUTATING = setOf("create_note", "update_note", "delete_note")

class ChatViewModel(
    private val clientId: String,
    private val repository: AssistantRepository = AssistantRepository(),
) : ViewModel() {

    private val _state = MutableStateFlow(ChatUiState())
    val state: StateFlow<ChatUiState> = _state.asStateFlow()
    private val nextId = AtomicLong(1)

    init {
        refreshHealth()
        refreshNotes()
    }

    fun refreshHealth() {
        viewModelScope.launch {
            val outcome = repository.health()
            _state.update {
                it.copy(health = outcome.getOrNull(), healthProblem = (outcome.exceptionOrNull() as? Problem)?.message)
            }
        }
    }

    fun refreshNotes() {
        viewModelScope.launch {
            val outcome = repository.notes(clientId)
            _state.update {
                it.copy(
                    notes = outcome.getOrNull()?.notes.orEmpty(),
                    notesProblem = (outcome.exceptionOrNull() as? Problem)?.message,
                )
            }
        }
    }

    fun send(text: String) {
        val message = text.trim()
        val state = _state.value
        if (state.busy || message.length < 3) {
            return
        }
        push(ChatEntry(nextId.getAndIncrement(), Role.USER, message))
        _state.update { it.copy(busy = true, asked = message, awaitingReply = false) }
        viewModelScope.launch {
            val outcome = repository.sendMessage(clientId, message, state.conversationId)
            outcome.fold(::apply, ::fail)
            _state.update { it.copy(busy = false) }
            refreshHealth()
        }
    }

    fun decide(entry: ChatEntry, accept: Boolean) {
        val pending = entry.pending
        val conversationId = _state.value.conversationId
        if (pending == null || conversationId == null || _state.value.busy) {
            return
        }
        val decision = if (accept) "Подтверждаю" else "Отменяю"
        _state.update {
            it.copy(
                entries = it.entries.map { item -> if (item.id == entry.id) item.copy(resolved = true) else item } +
                    ChatEntry(nextId.getAndIncrement(), Role.USER, "$decision: ${pending.title}"),
                busy = true,
                asked = "${pending.title} — ${decision.lowercase()}",
            )
        }
        viewModelScope.launch {
            val outcome = repository.decide(clientId, conversationId, pending.id, accept)
            outcome.fold(::apply, ::fail)
            _state.update { it.copy(busy = false) }
            refreshNotes()
            refreshHealth()
        }
    }

    private fun push(entry: ChatEntry) {
        _state.update { it.copy(entries = it.entries + entry) }
    }

    /** Ответ помощника в ленту; диалог продолжается с его идентификатора. */
    private fun apply(response: ChatResponse) {
        val meta = "${response.model} · ${response.tookMs / 1000} с · шагов: ${response.toolLog.size}"
        push(
            ChatEntry(
                id = nextId.getAndIncrement(), role = Role.ASSISTANT, text = response.reply, status = response.status.value,
                toolLog = response.toolLog, sources = response.sources, pending = response.pending, meta = meta,
            ),
        )
        _state.update { it.copy(conversationId = response.conversationId, awaitingReply = response.status == ChatResponse.Status.clarify) }
        if (response.toolLog.any { it.outcome == ToolCall.Outcome.ok && it.tool in MUTATING }) {
            refreshNotes()
        }
    }

    private fun fail(problem: Throwable) {
        val message = (problem as? Problem)?.message ?: "Не получилось: ${problem.message ?: "неизвестная ошибка"}"
        push(ChatEntry(nextId.getAndIncrement(), Role.SYSTEM, message))
        // Диалог умер по времени: следующая реплика начнёт новый.
        if ("устарел" in message) {
            _state.update { it.copy(conversationId = null, awaitingReply = false) }
        }
    }
}
