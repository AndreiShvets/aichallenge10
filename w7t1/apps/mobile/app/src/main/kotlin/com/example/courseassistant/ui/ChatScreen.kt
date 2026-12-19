package com.example.courseassistant.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.List
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.courseassistant.api.models.Health
import com.example.courseassistant.api.models.Note
import com.example.courseassistant.api.models.Source
import com.example.courseassistant.api.models.ToolCall

private val EXAMPLES = listOf(
    "Какая тема задания w3t1?",
    "Найди, какой порт у трекера в w4t5, и сохрани это в заметку с тегом w4t5",
    "Что у меня в заметках?",
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(viewModel: ChatViewModel) {
    val state by viewModel.state.collectAsStateWithLifecycle()
    var draft by rememberSaveable { mutableStateOf("") }
    var showNotes by rememberSaveable { mutableStateOf(false) }
    val listState = rememberLazyListState()

    // Новая запись или индикатор ожидания — лента прокручивается к последнему сообщению.
    LaunchedEffect(state.entries.size, state.busy) {
        val total = state.entries.size + if (state.busy) 1 else 0
        if (total > 0) {
            listState.animateScrollToItem(total - 1)
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Ассистент по курсу") },
                actions = {
                    HealthBadge(health = state.health, onRefresh = viewModel::refreshHealth)
                    IconButton(onClick = { showNotes = true }) {
                        Icon(Icons.AutoMirrored.Filled.List, contentDescription = "Мои заметки")
                    }
                },
            )
        },
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .imePadding(),
        ) {
            if (state.entries.isEmpty() && !state.busy) {
                Examples(onPick = viewModel::send)
            }
            LazyColumn(
                state = listState,
                modifier = Modifier.weight(1f),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(state.entries, key = { it.id }) { entry ->
                    MessageBubble(entry, busy = state.busy, onDecide = viewModel::decide)
                }
                if (state.busy) {
                    item(key = "waiting") { WaitingBubble(state.asked) }
                }
            }
            Composer(
                draft = draft,
                onDraft = { draft = it },
                busy = state.busy,
                awaitingReply = state.awaitingReply,
                onSend = {
                    viewModel.send(draft)
                    draft = ""
                },
            )
        }
    }

    if (showNotes) {
        NotesSheet(notes = state.notes, problem = state.notesProblem, onDismiss = { showNotes = false }, onRefresh = viewModel::refreshNotes)
    }
}

@Composable
private fun HealthBadge(health: Health?, onRefresh: () -> Unit) {
    val (label, color) = when {
        health == null -> "нет связи" to MaterialTheme.colorScheme.error
        health.status == Health.Status.ok -> "сервис: ок" to MaterialTheme.colorScheme.primary
        else -> "сервис: деградация" to MaterialTheme.colorScheme.tertiary
    }
    Text(text = label, style = MaterialTheme.typography.labelMedium, color = color, modifier = Modifier.padding(end = 4.dp))
    IconButton(onClick = onRefresh) {
        Icon(Icons.Default.Refresh, contentDescription = "Обновить состояние сервиса")
    }
}

@Composable
private fun Examples(onPick: (String) -> Unit) {
    Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text("Помощник знает документацию курса и работает с вашими заметками. Например:", style = MaterialTheme.typography.bodyMedium)
        EXAMPLES.forEach { example ->
            AssistChip(onClick = { onPick(example) }, label = { Text(example, maxLines = 2) })
        }
    }
}

@Composable
private fun MessageBubble(entry: ChatEntry, busy: Boolean, onDecide: (ChatEntry, Boolean) -> Unit) {
    val (arrangement, container, content) = when (entry.role) {
        Role.USER -> Triple(Alignment.End, MaterialTheme.colorScheme.primary, MaterialTheme.colorScheme.onPrimary)
        Role.SYSTEM -> Triple(Alignment.Center, MaterialTheme.colorScheme.tertiaryContainer, MaterialTheme.colorScheme.onTertiaryContainer)
        Role.ASSISTANT -> Triple(Alignment.Start, MaterialTheme.colorScheme.surfaceVariant, MaterialTheme.colorScheme.onSurfaceVariant)
    }
    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = when (arrangement) {
        Alignment.End -> Arrangement.End
        Alignment.Center -> Arrangement.Center
        else -> Arrangement.Start
    }) {
        Surface(
            shape = RoundedCornerShape(16.dp),
            color = container,
            contentColor = content,
            modifier = Modifier.widthIn(max = 360.dp),
        ) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(entry.text)
                if (entry.toolLog.isNotEmpty()) {
                    ToolLog(entry.toolLog)
                }
                if (entry.pending != null && entry.status == "confirm") {
                    ConfirmCard(entry, busy, onDecide)
                }
                if (entry.sources.isNotEmpty()) {
                    SourcesBlock(entry.sources)
                }
                if (entry.meta != null) {
                    Text(entry.meta, style = MaterialTheme.typography.labelSmall)
                }
            }
        }
    }
}

@Composable
private fun ToolLog(log: List<ToolCall>) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        log.forEach { item ->
            val args = if (item.arguments.length > 70) item.arguments.take(67) + "…" else item.arguments
            Text("→ ${item.tool}($args)", fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.labelSmall)
            val color = when (item.outcome) {
                ToolCall.Outcome.ok -> MaterialTheme.colorScheme.primary
                ToolCall.Outcome.error -> MaterialTheme.colorScheme.error
                else -> MaterialTheme.colorScheme.tertiary
            }
            Text("← ${item.summary}", fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.labelSmall, color = color)
        }
    }
}

@Composable
private fun ConfirmCard(entry: ChatEntry, busy: Boolean, onDecide: (ChatEntry, Boolean) -> Unit) {
    val pending = checkNotNull(entry.pending)
    Column(
        modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(
            text = (if (entry.resolved) "Заявка обработана: " else "Требуется подтверждение: ") + pending.title,
            style = MaterialTheme.typography.titleSmall,
        )
        Text(pending.arguments, fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.labelSmall, maxLines = 8)
        if (!entry.resolved) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = { onDecide(entry, true) }, enabled = !busy) { Text("Подтвердить") }
                TextButton(onClick = { onDecide(entry, false) }, enabled = !busy) { Text("Отменить") }
            }
        }
    }
}

@Composable
private fun SourcesBlock(sources: List<Source>) {
    var expanded by remember { mutableStateOf(false) }
    Column {
        TextButton(onClick = { expanded = !expanded }, contentPadding = PaddingValues(0.dp)) {
            Text("Источники · ${sources.size}", style = MaterialTheme.typography.labelMedium)
        }
        if (expanded) {
            sources.forEach { source ->
                Column(Modifier.padding(vertical = 4.dp)) {
                    Text("${source.source} · ${source.section}", style = MaterialTheme.typography.labelSmall)
                    Text(source.quote, style = MaterialTheme.typography.bodySmall, fontStyle = FontStyle.Italic)
                }
            }
        }
    }
}

@Composable
private fun WaitingBubble(asked: String) {
    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Start) {
        Surface(shape = RoundedCornerShape(16.dp), color = MaterialTheme.colorScheme.surfaceVariant) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("«$asked»", style = MaterialTheme.typography.titleSmall)
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                    Text("Помощник выбирает инструменты и думает…", style = MaterialTheme.typography.bodyMedium)
                }
            }
        }
    }
}

@Composable
private fun Composer(draft: String, onDraft: (String) -> Unit, busy: Boolean, awaitingReply: Boolean, onSend: () -> Unit) {
    Row(modifier = Modifier.fillMaxWidth().padding(8.dp), verticalAlignment = Alignment.CenterVertically) {
        OutlinedTextField(
            value = draft,
            onValueChange = onDraft,
            modifier = Modifier.weight(1f),
            enabled = !busy,
            maxLines = 4,
            placeholder = { Text(if (awaitingReply) "Ответьте помощнику…" else "Спросите о курсе или попросите заметку…") },
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
            keyboardActions = KeyboardActions(onSend = { onSend() }),
        )
        Spacer(Modifier.size(8.dp))
        Button(onClick = onSend, enabled = !busy && draft.trim().length >= 3) {
            Icon(Icons.AutoMirrored.Filled.Send, contentDescription = "Отправить")
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun NotesSheet(notes: List<Note>, problem: String?, onDismiss: () -> Unit, onRefresh: () -> Unit) {
    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp).navigationBarsPadding()) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Мои заметки · ${notes.size}", style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                IconButton(onClick = onRefresh) { Icon(Icons.Default.Refresh, contentDescription = "Обновить заметки") }
            }
            problem?.let { Text(it, color = Color(0xFFB00020), style = MaterialTheme.typography.bodySmall) }
            if (problem == null && notes.isEmpty()) {
                Text("Пока пусто. Попросите помощника: «сохрани в заметку, какой порт у трекера в w4t5».", style = MaterialTheme.typography.bodyMedium)
            }
            LazyColumn(modifier = Modifier.heightIn(max = 480.dp), contentPadding = PaddingValues(bottom = 16.dp)) {
                items(notes, key = { it.id }) { note ->
                    Column(Modifier.padding(vertical = 6.dp)) {
                        Text(note.title, style = MaterialTheme.typography.titleSmall)
                        if (note.tags.isNotEmpty()) {
                            Text(note.tags.joinToString(" ", prefix = "#"), style = MaterialTheme.typography.labelSmall)
                        }
                        Text(note.text, style = MaterialTheme.typography.bodySmall, maxLines = 6)
                        Text(note.updatedAt.replace("T", " ") + " · " + note.id, style = MaterialTheme.typography.labelSmall)
                    }
                }
            }
        }
    }
}
