import { useEffect, useMemo, useState } from 'react';
import { fetchCourseMap, type CourseMap } from '../api/service';

type MapNode = CourseMap['nodes'][number];

type Props = {
  busy: boolean;
  onAsk: (question: string) => void;
};

// Сетка карты: неделя — столбец, номер задания — строка; размеры подобраны под 7 × 5 заданий курса.
const WEEK_STEP = 150;
const ROW_STEP = 74;
const NODE_W = 116;
const NODE_H = 32;
const WEEK_X = (week: number) => 72 + (week - 1) * WEEK_STEP;
const ROW_Y = (number: number) => 64 + (number - 1) * ROW_STEP;

/** Ребро от задания-зависимости к заданию-предпосылке: выходит из середины стороны узла. */
function edgePath(from: MapNode, to: MapNode): string {
  const x1 = WEEK_X(from.week);
  const y1 = ROW_Y(from.number);
  const x2 = WEEK_X(to.week);
  const y2 = ROW_Y(to.number);
  if (from.week === to.week) {
    const toTop = to.number < from.number;
    const sy = y1 + (toTop ? -NODE_H / 2 : NODE_H / 2);
    const ey = y2 + (toTop ? NODE_H / 2 : -NODE_H / 2);
    const side = x1 + NODE_W / 2 + 46;
    return `M ${x1} ${sy} C ${side} ${sy}, ${side} ${ey}, ${x2} ${ey}`;
  }
  const toLeft = x2 < x1;
  const sx = toLeft ? x1 - NODE_W / 2 : x1 + NODE_W / 2;
  const ex = toLeft ? x2 + NODE_W / 2 : x2 - NODE_W / 2;
  const mid = (sx + ex) / 2;
  return `M ${sx} ${y1} C ${mid} ${y1}, ${mid} ${y2}, ${ex} ${y2}`;
}

/** Карта курса: задания по неделям и связи «опирается на»; выбранный узел подсвечивает соседей. */
export function CourseMapPanel({ busy, onAsk }: Props) {
  const [map, setMap] = useState<CourseMap | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  useEffect(() => {
    void fetchCourseMap().then((result) => {
      if (result.ok) {
        setMap(result.map);
        setProblem(null);
      } else {
        setProblem(result.message);
      }
    });
  }, []);

  const nodesById = useMemo(() => {
    const index = new Map<string, MapNode>();
    (map?.nodes ?? []).forEach((node) => index.set(node.id, node));
    return index;
  }, [map]);

  const selected = selectedId ? nodesById.get(selectedId) ?? null : null;
  const related = useMemo(() => {
    if (!selected || !map) {
      return new Map<string, 'dependency' | 'dependent'>();
    }
    const result = new Map<string, 'dependency' | 'dependent'>();
    map.edges.forEach((edge) => {
      if (edge.from === selected.id) {
        result.set(edge.to, 'dependency');
      }
      if (edge.to === selected.id) {
        result.set(edge.from, 'dependent');
      }
    });
    return result;
  }, [selected, map]);

  const toggle = (id: string) => setSelectedId((current) => (current === id ? null : id));

  return (
    <section className="course-map" aria-label="Карта курса">
      <header className="course-map__header">
        <h2>Карта курса</h2>
        <p className="muted">
          {map
            ? `Задания и их связи: ${map.nodes.length} заданий, ${map.edges.length} связей «опирается на». Нажмите на задание.`
            : 'Задания курса и связи между ними.'}
        </p>
      </header>
      {problem && <p className="notice notice--warn">{problem}</p>}
      {!problem && !map && <p className="muted">Загружаю карту курса…</p>}
      {map && (
        <div className="course-map__body">
          <svg
            className="course-map__svg"
            viewBox="0 0 1040 400"
            role="img"
            aria-label="Схема заданий курса по неделям и связей между ними"
          >
            <defs>
              <marker id="map-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
                <path d="M0,0 L8,4 L0,8 z" fill="#9ca3af" />
              </marker>
              <marker id="map-arrow-active" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
                <path d="M0,0 L8,4 L0,8 z" fill="#1d4ed8" />
              </marker>
            </defs>
            {[1, 2, 3, 4, 5, 6, 7].map((week) => (
              <text key={week} className="map__week" x={WEEK_X(week)} y={24} textAnchor="middle">
                Неделя {week}
              </text>
            ))}
            <g className="map__edges">
              {map.edges.map((edge) => {
                const from = nodesById.get(edge.from);
                const to = nodesById.get(edge.to);
                if (!from || !to) {
                  return null;
                }
                const active = selected !== null && (edge.from === selected.id || edge.to === selected.id);
                return (
                  <path
                    key={`${edge.from}->${edge.to}`}
                    d={edgePath(from, to)}
                    className={`map__edge${active ? ' map__edge--active' : ''}${selected && !active ? ' map__edge--dimmed' : ''}`}
                    markerEnd={`url(#${active ? 'map-arrow-active' : 'map-arrow'})`}
                  />
                );
              })}
            </g>
            <g className="map__nodes">
              {map.nodes.map((node) => {
                const kind = related.get(node.id);
                const state = selected?.id === node.id ? 'selected' : kind ? 'related' : selected ? 'dimmed' : '';
                return (
                  <g
                    key={node.id}
                    className={`map__node${state ? ` map__node--${state}` : ''}`}
                    role="button"
                    tabIndex={0}
                    aria-label={`${node.id} — ${node.title}`}
                    aria-pressed={selected?.id === node.id}
                    onClick={() => toggle(node.id)}
                    onKeyDown={(event) => {
                      if (event.key === 'Enter' || event.key === ' ') {
                        event.preventDefault();
                        toggle(node.id);
                      }
                    }}
                  >
                    <title>{`${node.id} — ${node.title}`}</title>
                    <rect x={WEEK_X(node.week) - NODE_W / 2} y={ROW_Y(node.number) - NODE_H / 2}
                          width={NODE_W} height={NODE_H} rx={NODE_H / 2} />
                    <text x={WEEK_X(node.week)} y={ROW_Y(node.number) + 4} textAnchor="middle">{node.id}</text>
                  </g>
                );
              })}
            </g>
          </svg>
          <aside className="map__detail" aria-live="polite">
            {!selected && (
              <p className="muted">
                Выберите задание на схеме: увидите, на что оно опирается, кто опирается на него,
                и сможете спросить ассистента.
              </p>
            )}
            {selected && (
              <>
                <h3 className="map__detail-title">{selected.id} — {selected.title}</h3>
                {selected.summary && <p className="map__detail-text">{selected.summary}</p>}
                {selected.topics.length > 0 && (
                  <div className="map__chips">
                    {selected.topics.map((topic) => <span key={topic} className="chip chip--static">{topic}</span>)}
                  </div>
                )}
                <p className="map__links">
                  <span className="muted">Опирается на: </span>
                  {selected.depends_on.length === 0 && <span className="muted">—</span>}
                  {selected.depends_on.map((id) => (
                    <button key={id} type="button" className="map__link" onClick={() => setSelectedId(id)}>{id}</button>
                  ))}
                </p>
                <p className="map__links">
                  <span className="muted">От него зависят: </span>
                  {[...related.entries()].filter(([, kind]) => kind === 'dependent').length === 0
                    && <span className="muted">—</span>}
                  {[...related.entries()].filter(([, kind]) => kind === 'dependent').map(([id]) => (
                    <button key={id} type="button" className="map__link" onClick={() => setSelectedId(id)}>{id}</button>
                  ))}
                </p>
                <button
                  type="button"
                  className="map__ask"
                  disabled={busy}
                  onClick={() => onAsk(`Какая тема задания ${selected.id}?`)}
                >
                  Спросить ассистента об этом
                </button>
              </>
            )}
          </aside>
        </div>
      )}
    </section>
  );
}
