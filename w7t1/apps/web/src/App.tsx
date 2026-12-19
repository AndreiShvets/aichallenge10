import { useCallback, useEffect, useState } from 'react';
import { askQuestion, fetchHealth, type Answer, type Health } from './api/service';
import { AnswerCard } from './components/AnswerCard';
import { HealthBadge } from './components/HealthBadge';
import { QuestionForm } from './components/QuestionForm';

const EXAMPLES = [
  'Какой порт слушает сервер chain в w4t5?',
  'Почему в w5t1 эмбеддинги делаются не через GigaChat?',
  'Какой размер окна у фиксированной нарезки в w5t1?',
];
// Состояние меняется, когда модель грузится или облако становится недоступно — проверяем регулярно.
const HEALTH_INTERVAL_MS = 30_000;

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [answers, setAnswers] = useState<Answer[]>([]);
  const [busy, setBusy] = useState(false);
  // Вопрос, который сейчас обрабатывается: поле очищается при отправке, а ждать приходится долго.
  const [asked, setAsked] = useState('');
  const [notice, setNotice] = useState('');

  const refreshHealth = useCallback(() => {
    void fetchHealth().then(setHealth);
  }, []);

  useEffect(() => {
    refreshHealth();
    const timer = window.setInterval(refreshHealth, HEALTH_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [refreshHealth]);

  async function handleAsk(question: string) {
    setBusy(true);
    setAsked(question);
    setNotice('');
    const result = await askQuestion(question);
    if (result.ok) {
      setAnswers((items) => [result.answer, ...items]);
    } else {
      setNotice(result.message);
    }
    setBusy(false);
    refreshHealth();
  }

  return (
    <main className="page">
      <header className="page__header">
        <h1>Ассистент по курсу AI #10</h1>
        <p className="page__lead">Отвечает на вопросы по документации курса — с цитатами из источника.</p>
      </header>

      <HealthBadge health={health} />

      <QuestionForm busy={busy} examples={EXAMPLES} onAsk={(question) => void handleAsk(question)} />

      {busy && (
        <div className="notice pending" role="status" aria-live="polite">
          <p className="pending__question">«{asked}»</p>
          <p className="pending__text">Ищу в документах и думаю — обычно до полутора минут; если подключается облако, дольше.</p>
        </div>
      )}
      {notice && (
        <p className="notice notice--warn" role="alert">
          {notice}
        </p>
      )}

      <section className="answers" aria-live="polite" aria-label="Ответы">
        {answers.map((answer) => (
          <AnswerCard key={`${answer.question}|${answer.took_ms}`} answer={answer} />
        ))}
        {answers.length === 0 && !busy && (
          <p className="muted page__empty">Задайте вопрос — ответ появится здесь вместе с цитатами.</p>
        )}
      </section>
    </main>
  );
}
