import { useCallback, useEffect, useRef, useState } from 'react';
import {
  decidePending, fetchHealth, fetchNotes, sendMessage,
  type ChatResponse, type Health, type Note,
} from './api/service';
import { ChatInput } from './components/ChatInput';
import { ChatThread, type ChatEntry } from './components/ChatThread';
import { CourseMapPanel } from './components/CourseMapPanel';
import { HealthBadge } from './components/HealthBadge';
import { NotesPanel } from './components/NotesPanel';

const EXAMPLES = [
  'Какая тема задания w3t1?',
  'Найди, какой порт у трекера в w4t5, и сохрани это в заметку с тегом w4t5',
  'Что у меня в заметках?',
];
// Состояние меняется, когда модель грузится или облако становится недоступно — проверяем регулярно.
const HEALTH_INTERVAL_MS = 30_000;
// После выполнения этих инструментов панель заметок устаревает.
const MUTATING = new Set(['create_note', 'update_note', 'delete_note']);

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [entries, setEntries] = useState<ChatEntry[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [awaitingReply, setAwaitingReply] = useState(false);
  const [busy, setBusy] = useState(false);
  const [asked, setAsked] = useState('');
  const [notes, setNotes] = useState<Note[]>([]);
  const [notesProblem, setNotesProblem] = useState<string | null>(null);
  const nextId = useRef(1);

  const refreshHealth = useCallback(() => {
    void fetchHealth().then(setHealth);
  }, []);

  const refreshNotes = useCallback(() => {
    void fetchNotes().then((result) => {
      if (result.ok) {
        setNotes(result.notes);
        setNotesProblem(null);
      } else {
        setNotesProblem(result.message);
      }
    });
  }, []);

  useEffect(() => {
    refreshHealth();
    refreshNotes();
    const timer = window.setInterval(refreshHealth, HEALTH_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [refreshHealth, refreshNotes]);

  function push(entry: Omit<ChatEntry, 'id'>): void {
    setEntries((items) => [...items, { id: nextId.current++, ...entry }]);
  }

  /** Ответ помощника в ленту; диалог продолжается с его идентификатором. */
  function apply(response: ChatResponse): void {
    setConversationId(response.conversation_id);
    setAwaitingReply(response.status === 'clarify');
    push({
      role: 'assistant', text: response.reply, status: response.status, toolLog: response.tool_log,
      sources: response.sources, pending: response.pending, model: response.model, tookMs: response.took_ms,
      answeredBy: response.answered_by,
    });
    if (response.tool_log.some((item) => item.outcome === 'ok' && MUTATING.has(item.tool))) {
      refreshNotes();
    }
  }

  function fail(message: string): void {
    push({ role: 'system', text: message });
    // Диалог умер по времени: следующая реплика начнёт новый.
    if (/устарел/.test(message)) {
      setConversationId(null);
      setAwaitingReply(false);
    }
  }

  async function handleSend(text: string) {
    push({ role: 'user', text });
    setBusy(true);
    setAsked(text);
    setAwaitingReply(false);
    const result = await sendMessage(text, conversationId);
    if (result.ok) {
      apply(result.response);
    } else {
      fail(result.message);
    }
    setBusy(false);
    refreshHealth();
  }

  async function handleDecide(entry: ChatEntry, accept: boolean) {
    if (!entry.pending || !conversationId) {
      return;
    }
    const decision = accept ? 'Подтверждаю' : 'Отменяю';
    setEntries((items) => items
      .map((item) => (item.id === entry.id ? { ...item, resolved: true } : item))
      .concat({ id: nextId.current++, role: 'user', text: `${decision}: ${entry.pending?.title ?? ''}` }));
    setBusy(true);
    setAsked(`${entry.pending.title} — ${decision.toLowerCase()}`);
    const result = await decidePending(conversationId, entry.pending.id, accept);
    if (result.ok) {
      apply(result.response);
      refreshNotes();
    } else {
      fail(result.message);
    }
    setBusy(false);
    refreshHealth();
  }

  return (
    <main className="page">
      <header className="page__header">
        <h1>Ассистент по курсу</h1>
        <p className="page__lead">
          Помощник по документации курса: отвечает с цитатами и работает с вашими заметками —
          изменения только после вашего подтверждения.
        </p>
      </header>

      <HealthBadge health={health} />

      <div className="layout">
        <section className="layout__chat">
          <ChatThread
            entries={entries}
            asked={asked}
            busy={busy}
            examples={EXAMPLES}
            onExample={(text) => void handleSend(text)}
            onDecide={(entry, accept) => void handleDecide(entry, accept)}
          />
          <ChatInput busy={busy} awaitingReply={awaitingReply} onSend={(text) => void handleSend(text)} />
        </section>
        <NotesPanel notes={notes} problem={notesProblem} onRefresh={refreshNotes} />
      </div>

      <CourseMapPanel busy={busy} onAsk={(question) => void handleSend(question)} />
    </main>
  );
}
