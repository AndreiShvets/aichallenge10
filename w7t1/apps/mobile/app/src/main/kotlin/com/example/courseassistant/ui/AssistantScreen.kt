package com.example.courseassistant.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Check
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.courseassistant.api.models.Answer
import com.example.courseassistant.api.models.Health
import com.example.courseassistant.api.models.Source

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AssistantScreen(viewModel: AssistantViewModel) {
    val state by viewModel.state.collectAsStateWithLifecycle()

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Ассистент по курсу") },
                actions = {
                    HealthBadge(health = state.health, onRefresh = viewModel::refreshHealth)
                },
            )
        },
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .imePadding()
                .verticalScroll(rememberScrollState())
                .padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            OutlinedTextField(
                value = state.question,
                onValueChange = viewModel::onQuestionChange,
                modifier = Modifier.fillMaxWidth(),
                enabled = !state.busy,
                placeholder = { Text("Спросите о документах курса…") },
                minLines = 2,
                maxLines = 5,
            )
            Button(
                onClick = viewModel::ask,
                modifier = Modifier.align(Alignment.End),
                enabled = !state.busy && state.question.isNotBlank(),
            ) {
                Text("Спросить")
            }

            state.health?.let { health ->
                if (health.status != Health.Status.ok) {
                    StatusNotice(health)
                }
            }
            if (state.health == null) {
                state.healthProblem?.let { ProblemCard(it) }
            }

            if (state.busy) {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text(
                        text = "«${state.askedQuestion}»",
                        style = MaterialTheme.typography.titleSmall,
                    )
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        CircularProgressIndicator(modifier = Modifier.size(20.dp), strokeWidth = 2.dp)
                        Text("Ищу в документах и думаю — обычно до полутора минут", style = MaterialTheme.typography.bodyMedium)
                    }
                }
            }

            state.problem?.let { ProblemCard(it) }
            state.result?.let { AnswerCard(it) }
        }
    }
}

@Composable
private fun HealthBadge(health: Health?, onRefresh: () -> Unit) {
    val (label, color) = when {
        health == null -> "нет связи" to MaterialTheme.colorScheme.error
        health.status == Health.Status.ok -> "сервис: ок" to MaterialTheme.colorScheme.primary
        else -> "сервис: деградация" to MaterialTheme.colorScheme.tertiary
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelMedium,
            color = color,
            modifier = Modifier.padding(end = 4.dp),
        )
        IconButton(onClick = onRefresh) {
            Icon(Icons.Default.Refresh, contentDescription = "Обновить состояние сервиса")
        }
    }
}

/** Какой компонент просел: от этого зависит, кто отвечает на вопросы. */
@Composable
private fun StatusNotice(health: Health) {
    val detail = when {
        !health.embedder.ok -> "Поиск по документам работает только по словам: ${health.embedder.detail}"
        !health.local.ok -> "Локальная модель недоступна, отвечает облако: ${health.local.detail}"
        !health.cloud.ok -> "Облако недоступно, отвечает только локальная модель: ${health.cloud.detail}"
        else -> "Один из компонентов сервиса работает с ограничениями."
    }
    NoticeCard(text = detail, color = MaterialTheme.colorScheme.tertiary)
}

@Composable
private fun ProblemCard(text: String) {
    NoticeCard(text = text, color = MaterialTheme.colorScheme.error)
}

@Composable
private fun NoticeCard(text: String, color: Color) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Row(modifier = Modifier.padding(12.dp), verticalAlignment = Alignment.Top) {
            Icon(Icons.Default.Close, contentDescription = null, tint = color, modifier = Modifier.size(18.dp))
            Text(text = text, modifier = Modifier.padding(start = 8.dp), style = MaterialTheme.typography.bodyMedium)
        }
    }
}

@Composable
private fun AnswerCard(answer: Answer) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            AnswerText(answer.answer)

            Text(
                text = "${answeredByLabel(answer.answeredBy)} · ${answer.tookMs / 1000} с · ${answer.retrieval.fragments} фрагм.",
                style = MaterialTheme.typography.labelMedium,
            )

            when (answer.answeredBy) {
                Answer.AnsweredBy.cloud -> Text(
                    text = "Локальная модель не прошла проверку (${answer.localAttempts} попыт.), ответил ${answer.model}",
                    style = MaterialTheme.typography.bodySmall,
                )
                else -> Unit
            }
            if (answer.cloudFailed) {
                Text(
                    text = "Облако не ответило. Ответ дан локальной моделью с замечаниями: ${answer.localFailures.joinToString()}",
                    style = MaterialTheme.typography.bodySmall,
                )
            }

            if (answer.sources.isNotEmpty()) {
                Text("Источники", style = MaterialTheme.typography.titleSmall)
                answer.sources.forEach { SourceItem(it) }
            }
        }
    }
}

/** Модель пишет ответ с разметкой Markdown; показываем заголовки и списки, остальное — как есть. */
@Composable
private fun AnswerText(text: String) {
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        text.lines().forEach { raw ->
            val line = raw.trimEnd()
            when {
                line.startsWith("#") -> Text(
                    text = line.trimStart('#').trim(),
                    style = MaterialTheme.typography.titleSmall,
                )
                line.startsWith("- ") || line.startsWith("* ") -> Text(
                    text = "•  " + line.drop(2),
                    style = MaterialTheme.typography.bodyMedium,
                )
                line.isNotEmpty() -> Text(text = line, style = MaterialTheme.typography.bodyMedium)
            }
        }
    }
}

@Composable
private fun SourceItem(source: Source) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.Top) {
        Icon(
            imageVector = if (source.verified) Icons.Default.Check else Icons.Default.Close,
            contentDescription = if (source.verified) "Цитата совпадает с источником" else "Цитата не найдена в источнике дословно",
            tint = if (source.verified) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.tertiary,
            modifier = Modifier.size(18.dp),
        )
        Column {
            Text("${source.source} · ${source.section}", style = MaterialTheme.typography.labelMedium)
            Text(source.quote, style = MaterialTheme.typography.bodySmall, fontStyle = FontStyle.Italic)
        }
    }
}

private fun answeredByLabel(answeredBy: Answer.AnsweredBy): String = when (answeredBy) {
    Answer.AnsweredBy.local -> "ответила локальная модель"
    Answer.AnsweredBy.cloud -> "ответило облако"
    Answer.AnsweredBy.rules -> "ответ по правилам, без модели"
}
