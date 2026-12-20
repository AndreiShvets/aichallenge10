import { ask, chat, confirmChat, getCourseMap, getHealth, listNotes, type Answer, type ChatResponse, type CourseMap, type Health, type Note } from './client';
import { deviceId } from './deviceId';

export type { Answer, ChatResponse, CourseMap, Health, Note } from './client';

// Облачная модель выбирает инструменты за секунды; запас — на медленный ответ и подтверждение.
export const REQUEST_TIMEOUT_MS = 60_000;
export const ASK_TIMEOUT_MS = 180_000;

export type AskResult = { ok: true; answer: Answer } | { ok: false; message: string };
export type ChatResult = { ok: true; response: ChatResponse } | { ok: false; message: string };
export type NotesResult = { ok: true; notes: Note[] } | { ok: false; message: string };
export type CourseMapResult = { ok: true; map: CourseMap } | { ok: false; message: string };

/** Текст ошибки из тела ответа контракта ({ error }) или запасное сообщение. */
function describeError(error: unknown): string {
  if (typeof error === 'object' && error !== null && 'error' in error && typeof error.error === 'string') {
    return error.error;
  }
  return 'Сервис ответил неожиданно. Попробуйте ещё раз.';
}

function describeFailure(failure: unknown): string {
  if (failure instanceof DOMException && failure.name === 'TimeoutError') {
    return 'Сервис не успел ответить. Попробуйте ещё раз.';
  }
  if (failure instanceof TypeError) {
    return 'Сервис недоступен. Проверьте соединение и попробуйте ещё раз.';
  }
  return describeError(failure);
}

export async function askQuestion(question: string): Promise<AskResult> {
  try {
    const { data, error } = await ask({ body: { question }, signal: AbortSignal.timeout(ASK_TIMEOUT_MS) });
    if (data) {
      return { ok: true, answer: data };
    }
    return { ok: false, message: describeError(error) };
  } catch (failure) {
    return { ok: false, message: describeFailure(failure) };
  }
}

/** Реплика в диалоге с помощником; заголовок устройства обязателен по контракту. */
export async function sendMessage(message: string, conversationId: string | null): Promise<ChatResult> {
  try {
    const { data, error } = await chat({
      body: conversationId ? { message, conversation_id: conversationId } : { message },
      headers: { 'X-Client-Id': deviceId() },
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    return data ? { ok: true, response: data } : { ok: false, message: describeError(error) };
  } catch (failure) {
    return { ok: false, message: describeFailure(failure) };
  }
}

/** Ответ на заявку: «да» выполняет изменение, «нет» отменяет. */
export async function decidePending(conversationId: string, pendingId: string, accept: boolean): Promise<ChatResult> {
  try {
    const { data, error } = await confirmChat({
      body: { conversation_id: conversationId, pending_id: pendingId, accept },
      headers: { 'X-Client-Id': deviceId() },
      signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    return data ? { ok: true, response: data } : { ok: false, message: describeError(error) };
  } catch (failure) {
    return { ok: false, message: describeFailure(failure) };
  }
}

export async function fetchNotes(): Promise<NotesResult> {
  try {
    const { data, error } = await listNotes({ headers: { 'X-Client-Id': deviceId() } });
    return data ? { ok: true, notes: data.notes } : { ok: false, message: describeError(error) };
  } catch (failure) {
    return { ok: false, message: describeFailure(failure) };
  }
}

/** Карта курса: готовый JSON из /api/course-map, модели не вызываются. */
export async function fetchCourseMap(): Promise<CourseMapResult> {
  try {
    const { data, error } = await getCourseMap({ signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) });
    return data ? { ok: true, map: data } : { ok: false, message: describeError(error) };
  } catch (failure) {
    return { ok: false, message: describeFailure(failure) };
  }
}

export async function fetchHealth(): Promise<Health | null> {
  try {
    const { data } = await getHealth();
    return data ?? null;
  } catch {
    return null;
  }
}
