// Идентификатор устройства: заметки и диалоги привязаны к нему, сервиса аккаунтов нет.
// Генерируется один раз и хранится в браузере; сервер не проверяет подлинность.
const KEY = 'course-assistant.device';
const PATTERN = /^[A-Za-z0-9_-]{8,64}$/;

export function deviceId(): string {
  let id = window.localStorage.getItem(KEY) ?? '';
  if (!PATTERN.test(id)) {
    id = window.crypto.randomUUID();
    window.localStorage.setItem(KEY, id);
  }
  return id;
}
