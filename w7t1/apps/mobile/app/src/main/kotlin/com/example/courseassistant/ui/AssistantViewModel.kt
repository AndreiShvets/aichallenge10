package com.example.courseassistant.ui

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.courseassistant.api.models.Answer
import com.example.courseassistant.api.models.Health
import com.example.courseassistant.data.AssistantRepository
import com.example.courseassistant.data.Problem
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

/** Всё, что видит экран: состояние сервиса, текст вопроса и итог последнего запроса. */
data class UiState(
    val health: Health? = null,
    val healthProblem: String? = null,
    val question: String = "",
    val busy: Boolean = false,
    // Вопрос, над которым думает модель: ждать приходится долго, и он должен быть виден у индикатора.
    val askedQuestion: String = "",
    val result: Answer? = null,
    val problem: String? = null,
)

class AssistantViewModel(
    private val repository: AssistantRepository = AssistantRepository(),
) : ViewModel() {

    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state.asStateFlow()

    init {
        refreshHealth()
    }

    fun onQuestionChange(value: String) {
        _state.update { it.copy(question = value) }
    }

    fun refreshHealth() {
        viewModelScope.launch {
            val outcome = repository.health()
            _state.update {
                it.copy(
                    health = outcome.getOrNull(),
                    healthProblem = (outcome.exceptionOrNull() as? Problem)?.message,
                )
            }
        }
    }

    fun ask() {
        val state = _state.value
        val question = state.question.trim()
        if (state.busy || question.isEmpty()) {
            return
        }
        // Предыдущий ответ убираем сразу, чтобы не выдавать его за ответ на новый вопрос.
        _state.update { it.copy(busy = true, askedQuestion = question, result = null, problem = null) }
        viewModelScope.launch {
            val outcome = repository.ask(question)
            _state.update {
                it.copy(
                    busy = false,
                    result = outcome.getOrNull(),
                    problem = (outcome.exceptionOrNull() as? Problem)?.message,
                )
            }
        }
    }
}
