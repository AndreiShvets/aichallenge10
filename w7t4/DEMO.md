# w7t4 — сценарий показа (Linux, ~7 минут)

Два терминала: **СЕРВЕР** — `ssh -i .ssh/id_ed25519 veai@157.22.189.108`, затем `cd ~/course-assistant`;
**ДОМА** — локальная консоль. Перед показом один раз прогреть кэш: выполнить первый вопрос из шага 1
(локальная модель отвечает 60–90 с, в показе все повторы должны быть мгновенными).

Ловушка, найденная в этом задании: ручной перезапуск на сервере должен получать тег образа явно, иначе
поднимется устаревший `latest`. Поэтому перед показом:

```bash
# СЕРВЕР
cp .env .env.demo_backup
export BACKEND_IMAGE=$(docker inspect course-assistant-backend-1 --format '{{.Config.Image}}')
echo $BACKEND_IMAGE        # ghcr.io/andreishvets/aichallenge10-w7t1-backend:sha-…
```

## 1. Кэш: повторный вопрос не платит за модель (1 мин)

```bash
# ДОМА — первый раз ответ готов (прогрев), смотрим заголовок и время
curl -s -i -X POST http://157.22.189.108/api/ask -H 'Content-Type: application/json' \
  -d '{"question":"Какой порт у трекера в w4t5?"}' | grep -i '^HTTP\|x-cache\|"took_ms"'
# X-Cache: miss, took_ms ~60000 — ответала модель

# Тот же вопрос другим регистром и без знака вопроса — из кэша
curl -s -i -X POST http://157.22.189.108/api/ask -H 'Content-Type: application/json' \
  -d '{"question":"какой порт у трекера в w4t5"}' | grep -i '^HTTP\|x-cache\|"took_ms"'
# X-Cache: hit, took_ms 0

# Чат: «спасибо» отвечает правило — модель не вызывается вовсе
curl -s -X POST http://157.22.189.108/api/chat -H 'Content-Type: application/json' -H 'X-Client-Id: demo-device-0001' \
  -d '{"message":"Спасибо"}' | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["reply"], "| took_ms", d["took_ms"], "| model:", repr(d["model"]))'
```

Сказать: кэшируются только ответы на чтение — вопросы курса и первые реплики агента через инструменты
чтения; записи и заметки устройства не кэшируются никогда.

## 2. Короткий промпт: инструменты по намерению (1 мин)

```bash
# ДОМА
cd ~/ai/aichallenge10/w7t1/backend && MODEL_PROVIDER=stub python3 -c "
import json
from tools import ToolRegistry, TOOLS
from observer import OBSERVER_TOOLS
from agent import SYSTEM_PROMPT, tools_for
r = ToolRegistry(TOOLS + OBSERVER_TOOLS); est = lambda x: len(json.dumps(x, ensure_ascii=False)) // 4
print('все схемы:', len(r.schemas()), 'инструментов ~', est(SYSTEM_PROMPT) + est(r.schemas()), 'токенов на шаг')
for q in ['Какая тема задания w3t1?', 'Сохрани заметку про порты w4t5', 'Сколько стоил последний час?']:
    s = r.schemas(tools_for(q)); print(f'{q!r}: {len(s)} инструментов ~ {est(SYSTEM_PROMPT) + est(s)} токенов')
"
```

Ожидание: 15 инструментов ≈ 1 770 → вопрос курса 5 инструментов ≈ 850, заметки ≈ 1 350, наблюдатель ≈ 1 260.

## 3. Нагрузка: 6 потоков, 26 запросов (2 мин)

```bash
# СЕРВЕР (скрипт уже на сервере: ~/w7t4_load_test.py)
python3 ~/w7t4_load_test.py --base http://127.0.0.1 --prometheus http://127.0.0.1:9090 --parallel 6 --repeat 2 --label demo
```

Смотреть в таблице: «Статусы 200: 26», «Из кэша» — вторые раунды без модели, p50 единицы секунд,
«Ошибки моделей 0», «Отказы очереди» 0. Для сравнения назвать цифры «до» из README: 13 из 39 ответов,
19 таймаутов клиента, 680 с.

## 4. Лимит: понятное 429 (1,5 мин)

```bash
# СЕРВЕР — лимит 3 запроса в час на устройство
printf '\nRATE_LIMIT_PER_HOUR=3\n' >> .env
docker compose up -d backend   # $BACKEND_IMAGE уже экспортирован
sleep 20

# ДОМА
for i in 1 2 3 4; do curl -s -w ' [%{http_code}]\n' -X POST http://157.22.189.108/api/chat \
  -H 'Content-Type: application/json' -H 'X-Client-Id: demo-limit-device-1' \
  -d '{"message":"Спасибо"}' | cut -c1-120; done
# 200, 200, 200, 429 {"error": "Лимит 3 запросов в час для устройства исчерпан. Повторите через 60 мин."}

# Соседнее устройство не затронуто
curl -s -w ' [%{http_code}]\n' -X POST http://157.22.189.108/api/chat -H 'Content-Type: application/json' \
  -H 'X-Client-Id: demo-limit-device-2' -d '{"message":"Спасибо"}' | cut -c1-60

# СЕРВЕР — вернуть как было
cp .env.demo_backup .env && docker compose up -d backend
```

Дневной бюджет (`DAILY_TOKEN_BUDGET`) ведёт себя так же: 429 «Дневной бюджет сервиса исчерпан: 3 690 токенов
из 2 500. Возобновится в 00:00 МСК» — проверено на сервере, в показе не повторяем (ждать полночь не будем).

## 5. Отказ моделей: пользователь получает текст, а не пустоту (1,5 мин)

```bash
# СЕРВЕР — локальная модель выключена
docker stop course-assistant-ollama-1

# ДОМА — health показывает, что именно упало; вопрос уходить в облако и отвечается
curl -s http://157.22.189.108/api/health | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["status"], "| local:", d["local"]["detail"][:70])'
curl -s -X POST http://157.22.189.108/api/ask -H 'Content-Type: application/json' \
  -d '{"question":"Что делали в w5t3?"}' | python3 -c 'import json,sys; d=json.load(sys.stdin); print("answered_by:", d["answered_by"], "|", d["answer"][:80])'

# СЕРВЕР — теперь и облако: неверный ключ
sed -i 's/^GIGACHAT_CREDENTIALS=.*/GIGACHAT_CREDENTIALS=invalid/' .env
docker compose up -d backend   # поднимет и ollama — поэтому останавливаем её ещё раз
docker stop course-assistant-ollama-1; sleep 20

# ДОМА — оба канала мертвы: быстрые честные 503, заметки работают
curl -s -w ' [%{http_code} %{time_total}s]\n' -X POST http://157.22.189.108/api/ask -H 'Content-Type: application/json' \
  -d '{"question":"какой порт у трекера в w4t5"}'   # {"error": "Не ответила ни локальная модель, ни облако…"} [503]
curl -s -w ' [%{http_code}]\n' -X POST http://157.22.189.108/api/chat -H 'Content-Type: application/json' \
  -H 'X-Client-Id: demo-device-0001' -d '{"message":"Какие задания в неделе 4?"}'
curl -s -w ' [%{http_code}]\n' http://157.22.189.108/api/notes -H 'X-Client-Id: demo-device-0001'

# СЕРВЕР — вернуть
cp .env.demo_backup .env && docker compose up -d backend; sleep 20
```

## 6. Зависший шаг: таймаут → повтор → честный частичный ответ (1 мин)

```bash
# СЕРВЕР — шагу агента даём 1 секунду (GigaChat обычно нужен 2–5 с)
printf '\nAGENT_STEP_TIMEOUT=1\n' >> .env && docker compose up -d backend; sleep 20

# ДОМА
curl -s -X POST http://157.22.189.108/api/chat -H 'Content-Type: application/json' -H 'X-Client-Id: demo-timeout-device' \
  -d '{"message":"Найди в курсе тему w4t5 и сохрани заметку с выводом"}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["reply"][:200]); print([ (t["tool"], t["outcome"]) for t in d["tool_log"] ])'
# «Модель перестала отвечать (…таймаут ответа…). Успел сделать: list_tasks → ok; search_course → ok; …»

# СЕРВЕР — вернуть
cp .env.demo_backup .env && docker compose up -d backend && rm .env.demo_backup
```

## 7. Метрики (Grafana)

`http://157.22.189.108/grafana` → дашборд «Ассистент по курсу — сервис и модели», нижний ряд:
«Кэш ответов за час: попадания и промахи», «Отказы: лимиты и очередь (429 / busy)»,
«Ожидание в очереди к модели, p95», «Доля попаданий в кэш за час».
