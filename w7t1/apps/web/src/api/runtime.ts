import type { CreateClientConfig } from './generated/client.gen';

// Клиент создаётся с этой конфигурацией, поэтому адрес задан с самого первого запроса.
// Веб и API раздаёт один сервер — путь относителен к адресу самой страницы.
// В разработке /api проксируется к локальному бэкенду (см. vite.config.ts).
export const createClientConfig: CreateClientConfig = (config) => ({
  ...config,
  baseUrl: window.location.origin,
});
