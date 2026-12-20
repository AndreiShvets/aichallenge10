// Идентификатор устройства: заметки и диалоги привязаны к нему, сервиса аккаунтов нет.
// Генерируется один раз и хранится в браузере; сервер не проверяет подлинность.
const KEY = 'course-assistant.device';
const PATTERN = /^[A-Za-z0-9_-]{8,64}$/;

// crypto.randomUUID есть только в защищённом контексте (HTTPS, localhost), а сервис открыт по HTTP:
// на странице без HTTPS каждый запрос падал бы до отправки. getRandomValues доступен везде.
function randomId(): string {
  const bytes = new Uint8Array(16);
  if (typeof window.crypto?.getRandomValues === 'function') {
    window.crypto.getRandomValues(bytes);
  } else {
    for (let index = 0; index < bytes.length; index += 1) bytes[index] = Math.floor(Math.random() * 256);
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

export function deviceId(): string {
  let id = window.localStorage.getItem(KEY) ?? '';
  if (!PATTERN.test(id)) {
    id = randomId();
    window.localStorage.setItem(KEY, id);
  }
  return id;
}
