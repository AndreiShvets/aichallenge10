import type { Health } from '../api/client';

function component(health: Health | null, name: 'local' | 'cloud' | 'embedder', title: string) {
  const part = health?.[name];
  if (!part) {
    return { title, ready: false, detail: 'нет ответа от сервиса', model: '' };
  }
  return { title, ready: part.ok, detail: part.detail, model: part.model };
}

/** Состояние сервиса: одна строка-итог и три компонента, чтобы было видно, что именно недоступно. */
export function HealthBadge({ health }: { health: Health | null }) {
  const parts = [component(health, 'local', 'локальная модель'), component(health, 'embedder', 'поиск по вектору'),
                 component(health, 'cloud', 'облако')];
  const allReady = health?.status === 'ok';
  return (
    <section className="health" aria-label="Состояние сервиса">
      <div className={`health__status ${health ? (allReady ? 'health__status--ok' : 'health__status--warn') : 'health__status--muted'}`}>
        <span className="dot" aria-hidden="true" />
        {!health ? 'сервис не отвечает' : allReady ? 'сервис готов' : 'часть компонентов недоступна'}
        {health ? ` · индекс: ${health.index.chunks} фрагментов · версия ${health.version}` : ''}
      </div>
      <ul className="health__parts">
        {parts.map((part) => (
          <li key={part.title} className={part.ready ? 'ok' : 'warn'} title={part.detail || part.model}>
            <span className="dot" aria-hidden="true" />
            {part.title}
            {!part.ready && part.detail ? ` — ${part.detail}` : ''}
          </li>
        ))}
      </ul>
    </section>
  );
}
