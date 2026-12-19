import type { Answer } from '../api/client';

type Tone = 'ok' | 'warn' | 'muted';

/** Кто ответил и почему — главная строка карточки: по ней видно, как сработало правило переключения. */
function explain(answer: Answer): { label: string; tone: Tone; note: string } {
  if (answer.answered_by === 'rules') {
    return { label: 'ответило правило', tone: 'muted',
             note: 'В документах курса ничего не нашлось — модель не вызывалась.' };
  }
  if (answer.answered_by === 'local') {
    return { label: 'локальная модель', tone: 'ok',
             note: `${answer.model || 'локальная модель'} ответила сама, проверка пройдена.` };
  }
  return { label: 'облако', tone: 'warn',
           note: `Локальная модель не прошла проверку (${answer.local_failures.join('; ')}), поэтому ответило облако.` };
}

function seconds(tookMs: number): string {
  return `${(tookMs / 1000).toFixed(1)} с`;
}

export function AnswerCard({ answer }: { answer: Answer }) {
  const who = explain(answer);
  return (
    <article className="card">
      <header className="card__header">
        <h2 className="card__question">{answer.question}</h2>
        <div className="card__meta">
          <span className={`badge badge--${who.tone}`}>{who.label}</span>
          <span className="muted">{seconds(answer.took_ms)}</span>
        </div>
      </header>

      {answer.cloud_failed && (
        <p className="notice notice--warn">
          Облако не ответило. Ответ дан локальной моделью, но к нему есть замечания: {answer.local_failures.join('; ')}.
        </p>
      )}

      <div className={`card__answer ${answer.found ? '' : 'card__answer--empty'}`}>
        {!answer.found && <p className="card__verdict">Ответа в документах курса нет</p>}
        <p>{answer.answer}</p>
      </div>

      {answer.sources.length > 0 && (
        <section className="sources" aria-label="Источники">
          <h3 className="sources__title">Источники</h3>
          <ul className="sources__list">
            {answer.sources.map((source) => (
              <li key={`${source.source}|${source.section}|${source.quote}`} className="source">
                <div className="source__head">
                  <span className="source__file">{source.source}</span>
                  {source.section && <span className="source__section">{source.section}</span>}
                  <span className={`mark ${source.verified ? 'mark--ok' : 'mark--warn'}`}>
                    {source.verified ? 'дословно' : 'цитата не найдена дословно'}
                  </span>
                </div>
                <blockquote className="source__quote">{source.quote}</blockquote>
              </li>
            ))}
          </ul>
        </section>
      )}

      <footer className="card__footer">
        <p className="muted">{who.note}</p>
        <p className="muted">
          поиск: {answer.retrieval.method === 'vector+bm25' ? 'вектор + слова' : 'только слова'}
          {answer.retrieval.best_cosine > 0 ? ` · сходство ${answer.retrieval.best_cosine.toFixed(2)}` : ''}
          {` · фрагментов: ${answer.retrieval.fragments}`}
          {answer.answered_by !== 'rules' ? ` · попыток локальной модели: ${answer.local_attempts}` : ''}
        </p>
      </footer>
    </article>
  );
}
