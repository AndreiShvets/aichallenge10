import { useState, type FormEvent } from 'react';

type Props = {
  busy: boolean;
  examples: readonly string[];
  onAsk: (question: string) => void;
};

const MIN_QUESTION = 3; // те же границы, что в контракте
const MAX_QUESTION = 1000;

export function QuestionForm({ busy, examples, onAsk }: Props) {
  const [question, setQuestion] = useState('');

  function submit(event: FormEvent) {
    event.preventDefault();
    const trimmed = question.trim();
    if (trimmed.length < MIN_QUESTION || busy) {
      return;
    }
    onAsk(trimmed);
    setQuestion('');
  }

  const tooShort = question.trim().length > 0 && question.trim().length < MIN_QUESTION;

  return (
    <form className="form" onSubmit={submit}>
      <label className="form__label" htmlFor="question">Вопрос по документации курса</label>
      <div className="form__row">
        <input
          id="question"
          className="form__input"
          value={question}
          maxLength={MAX_QUESTION}
          placeholder="Например: какой порт слушает сервер chain в w4t5?"
          autoComplete="off"
          onChange={(event) => setQuestion(event.target.value)}
        />
        <button className="form__button" type="submit" disabled={busy || tooShort}>
          {busy ? 'Думаю…' : 'Спросить'}
        </button>
      </div>
      {tooShort && <p className="form__hint">Нужно хотя бы {MIN_QUESTION} символа.</p>}
      <div className="form__examples">
        <span className="form__examples-label">Попробуйте:</span>
        {examples.map((example) => (
          <button key={example} type="button" className="chip" disabled={busy} onClick={() => onAsk(example)}>
            {example}
          </button>
        ))}
      </div>
    </form>
  );
}
