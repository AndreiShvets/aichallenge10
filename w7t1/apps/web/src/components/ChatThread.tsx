import type { PendingAction, Source, ToolCall } from '../api/client';

/** Одна запись ленты диалога: реплика пользователя, ответ помощника или сообщение сервиса. */
export type ChatEntry = {
  id: number;
  role: 'user' | 'assistant' | 'system';
  text: string;
  status?: 'answer' | 'clarify' | 'confirm';
  toolLog?: ToolCall[];
  sources?: Source[];
  pending?: PendingAction;
  resolved?: boolean; // по заявке уже принято решение — кнопки скрыты
  model?: string;
  tookMs?: number;
  answeredBy?: 'model' | 'rule' | 'cache'; // кто ответил: модель, правило без модели или кэш
};

type Props = {
  entries: ChatEntry[];
  asked: string;
  busy: boolean;
  examples: readonly string[];
  onExample: (text: string) => void;
  onDecide: (entry: ChatEntry, accept: boolean) => void;
};

function showArguments(args: string): string {
  return args.length > 90 ? `${args.slice(0, 87)}…` : args;
}

const ORIGIN_HINTS = {
  cache: 'Повторный вопрос: ответ взят из кэша, модель не вызывалась',
  rule: 'Короткая реплика — отвечает код, модель не вызывалась',
} as const;

/** Явный признак происхождения ответа: «из кэша», «правило · без модели» или имя модели. */
function OriginBadge({ answeredBy, model }: { answeredBy?: ChatEntry['answeredBy']; model?: string }) {
  if (!answeredBy) {
    return null;
  }
  if (answeredBy === 'model') {
    return <span className="badge badge--model">{model || 'модель'}</span>;
  }
  return (
    <span className={`badge badge--${answeredBy}`} title={ORIGIN_HINTS[answeredBy]}>
      {answeredBy === 'cache' ? '⚡ из кэша' : 'правило · без модели'}
    </span>
  );
}

export function ChatThread({ entries, asked, busy, examples, onExample, onDecide }: Props) {
  return (
    <section className="thread" aria-live="polite" aria-label="Диалог с помощником">
      {entries.length === 0 && !busy && (
        <div className="thread__empty">
          <p>Помощник знает документацию курса и умеет работать с вашими заметками. Например:</p>
          <div className="form__examples">
            {examples.map((example) => (
              <button key={example} type="button" className="chip" onClick={() => onExample(example)}>
                {example}
              </button>
            ))}
          </div>
        </div>
      )}

      {entries.map((entry) => (
        <article key={entry.id} className={`msg msg--${entry.role}`}>
          <p className="msg__text">{entry.text}</p>

          {entry.toolLog && entry.toolLog.length > 0 && (
            <ul className="tools" aria-label="Вызовы инструментов">
              {entry.toolLog.map((item, index) => (
                <li key={`${entry.id}-${index}`} className={`tools__item tools__item--${item.outcome}`}>
                  <span className="tools__arrow">→</span>
                  <code>{item.tool}({showArguments(item.arguments)})</code>
                  <span className="tools__arrow">←</span>
                  <span className="tools__summary">{item.summary}</span>
                </li>
              ))}
            </ul>
          )}

          {entry.pending && entry.status === 'confirm' && (
            <div className={`confirm ${entry.resolved ? 'confirm--resolved' : ''}`}>
              <p className="confirm__title">
                {entry.resolved ? 'Заявка обработана: ' : 'Требуется подтверждение: '}
                <strong>{entry.pending.title}</strong>
              </p>
              <pre className="confirm__args">{entry.pending.arguments}</pre>
              {!entry.resolved && (
                <div className="confirm__actions">
                  <button type="button" className="form__button" disabled={busy} onClick={() => onDecide(entry, true)}>
                    Подтвердить
                  </button>
                  <button type="button" className="form__button form__button--secondary" disabled={busy} onClick={() => onDecide(entry, false)}>
                    Отменить
                  </button>
                </div>
              )}
            </div>
          )}

          {entry.sources && entry.sources.length > 0 && (
            <details className="sources">
              <summary>Источники · {entry.sources.length}</summary>
              <ul className="sources__list">
                {entry.sources.map((source) => (
                  <li key={`${source.source}|${source.section}|${source.quote}`} className="source">
                    <span className="source__file">{source.source}</span>
                    {source.section && <span className="source__section">{source.section}</span>}
                    <blockquote className="source__quote">{source.quote}</blockquote>
                  </li>
                ))}
              </ul>
            </details>
          )}

          {(entry.model || entry.answeredBy) && (
            <p className="msg__meta muted">
              <OriginBadge answeredBy={entry.answeredBy} model={entry.model} />
              {' '}{((entry.tookMs ?? 0) / 1000).toFixed(1).replace('.', ',')} с
              {entry.toolLog && entry.toolLog.length > 0 ? ` · шагов: ${entry.toolLog.length}` : ''}
            </p>
          )}
        </article>
      ))}

      {busy && (
        <article className="msg msg--assistant msg--waiting" role="status">
          <p className="msg__asked">«{asked}»</p>
          <p className="muted msg__waiting">Помощник выбирает инструменты и думает — обычно несколько секунд…</p>
        </article>
      )}
    </section>
  );
}
