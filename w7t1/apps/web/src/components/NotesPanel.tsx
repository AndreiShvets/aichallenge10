import type { Note } from '../api/client';

type Props = {
  notes: Note[];
  problem: string | null;
  onRefresh: () => void;
};

/** Заметки устройства — то, что помощник создавал через подтверждения; видно результат изменений. */
export function NotesPanel({ notes, problem, onRefresh }: Props) {
  return (
    <aside className="notes" aria-label="Заметки устройства">
      <header className="notes__header">
        <h2>Мои заметки <span className="muted">· {notes.length}</span></h2>
        <button type="button" className="notes__refresh" onClick={onRefresh} aria-label="Обновить заметки">↻</button>
      </header>
      {problem && <p className="notice notice--warn">{problem}</p>}
      {!problem && notes.length === 0 && (
        <p className="muted">Пока пусто. Попросите помощника: «сохрани в заметку, какой порт у трекера в w4t5».</p>
      )}
      <ul className="notes__list">
        {notes.map((note) => (
          <li key={note.id} className="note">
            <h3 className="note__title">{note.title}</h3>
            {note.tags.length > 0 && (
              <div className="note__tags">
                {note.tags.map((tag) => <span key={tag} className="chip chip--static">{tag}</span>)}
              </div>
            )}
            <p className="note__text">{note.text}</p>
            <p className="note__meta muted">{note.updated_at.replace('T', ' ')} · {note.id}</p>
          </li>
        ))}
      </ul>
    </aside>
  );
}
