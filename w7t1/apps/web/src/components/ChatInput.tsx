import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';

const MIN_MESSAGE = 3; // те же границы, что в контракте
const MAX_MESSAGE = 1000;

type Props = {
  busy: boolean;
  awaitingReply: boolean; // помощник задал уточняющий вопрос — ввод подсказывает это
  onSend: (message: string) => void;
};

export function ChatInput({ busy, awaitingReply, onSend }: Props) {
  const [message, setMessage] = useState('');
  const field = useRef<HTMLTextAreaElement>(null);

  // После ответа помощника фокус возвращается в поле: диалог продолжается без лишнего клика.
  useEffect(() => {
    if (!busy) {
      field.current?.focus();
    }
  }, [busy]);

  function submit() {
    const trimmed = message.trim();
    if (trimmed.length < MIN_MESSAGE || busy) {
      return;
    }
    onSend(trimmed);
    setMessage('');
  }

  function onFormSubmit(event: FormEvent) {
    event.preventDefault();
    submit();
  }

  function onKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    // Enter отправляет, Shift+Enter переносит строку — как в мессенджерах.
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  }

  const tooShort = message.trim().length > 0 && message.trim().length < MIN_MESSAGE;

  return (
    <form className="composer" onSubmit={onFormSubmit}>
      <label className="form__label" htmlFor="message">Сообщение помощнику</label>
      <div className="composer__row">
        <textarea
          id="message"
          ref={field}
          className="composer__input"
          value={message}
          rows={1}
          maxLength={MAX_MESSAGE}
          disabled={busy}
          placeholder={awaitingReply ? 'Ответьте помощнику…' : 'Спросите о курсе или попросите сохранить заметку…'}
          onChange={(event) => setMessage(event.target.value)}
          onKeyDown={onKeyDown}
        />
        <button className="form__button" type="submit" disabled={busy || tooShort}>
          {busy ? 'Думаю…' : 'Отправить'}
        </button>
      </div>
      {tooShort && <p className="form__hint">Нужно хотя бы {MIN_MESSAGE} символа.</p>}
    </form>
  );
}
