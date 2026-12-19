import { ask, getHealth, type Answer, type Health } from './client';

export type { Answer, Health } from './client';

// Локальная модель на сервере работает на процессоре: ответ может занять десятки секунд.
export const REQUEST_TIMEOUT_MS = 180_000;

export type AskResult = { ok: true; answer: Answer } | { ok: false; message: string };

/** Текст ошибки из тела ответа контракта ({ error }) или запасное сообщение. */
function describeError(error: unknown): string {
  if (typeof error === 'object' && error !== null && 'error' in error && typeof error.error === 'string') {
    return error.error;
  }
  return 'Сервис ответил неожиданно. Попробуйте ещё раз.';
}

function describeFailure(failure: unknown): string {
  if (failure instanceof DOMException && failure.name === 'TimeoutError') {
    return 'Сервис не успел ответить за три минуты. Попробуйте ещё раз.';
  }
  if (failure instanceof TypeError) {
    return 'Сервис недоступен. Проверьте соединение и попробуйте ещё раз.';
  }
  return describeError(failure);
}

export async function askQuestion(question: string): Promise<AskResult> {
  try {
    const { data, error } = await ask({ body: { question }, signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) });
    if (data) {
      return { ok: true, answer: data };
    }
    return { ok: false, message: describeError(error) };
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
