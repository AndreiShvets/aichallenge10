# Демонстрация w7t1 — «Ассистент по курсу»

Сценарий для консоли Linux. Все пути — от корня репозитория. Адрес сервера:
`http://157.22.189.108`. Полный прогон — около 10 минут, из них половина — ожидание
модели и конвейера.

> После w7t2 форма вопроса в вебе и приложении заменена чатом с агентом. Шаги 3, 4 и 6 ниже
> описывают интерфейс на момент w7t1; `POST /api/ask` работает как раньше, а сценарий с чатом —
> в [w7t2/DEMO.md](../w7t2/DEMO.md).

## 1. Контракт — единый источник (1 минута)

```bash
sed -n '1,25p' w7t1/openapi/openapi.yaml          # что обещает API
git check-ignore w7t1/apps/web/src/api/generated  # клиенты не хранятся в репозитории
cd w7t1/apps/web && npm run generate              # клиент TypeScript появляется из контракта
grep -c "export const" src/api/generated/sdk.gen.ts   # 3 метода: health, ask, contract
```

Рассказ: тот же YAML читает генератор Kotlin для Android — ручного кода API-клиента нет ни в одном слое.

## 2. Бэкенд без моделей и ключа — проверка контракта (1 минута)

```bash
cd w7t1/backend && MODEL_PROVIDER=stub python3 app.py &
cd ../apps/web && npm run contract -- http://127.0.0.1:8080     # 15 PASS, «Контракт соблюдён»
curl -s -X POST http://127.0.0.1:8080/api/ask -H 'Content-Type: application/json' \
     -d '{"question":"а"}' -w '  ← HTTP %{http_code}\n'         # ошибка в форме контракта
kill %1
```

## 3. Веб локально (2 минуты)

```bash
cd w7t1/backend && MODEL_PROVIDER=stub python3 app.py &      # заглушка понадобится и в шаге 4
cd ../apps/web && npm run dev        # открыть http://127.0.0.1:5173
```

В браузере: индикатор «сервис: ок» → вопрос «Какой порт слушает сервер chain в w4t5?» →
карточка ответа с цитатой, пометкой «цитата дословная», кто ответил и за сколько.

## 4. Приложение Android (2 минуты)

Бэкенд-заглушка из шага 3 всё ещё работает — тест клиента ходит именно в него.

```bash
cd w7t1/apps/mobile
JAVA_HOME=~/.local/android/jdk sh gradlew testDebugUnitTest assembleDebug
ls -la app/build/outputs/apk/debug/app-debug.apk
jobs; kill %1          # остановить заглушку после показа
```

Рассказ: тест клиента ходит тем же сгенерированным Kotlin-клиентом в живой бэкенд —
это мобильный слой без телефона. APK ставится на телефон: `adb install` или передачей файла.

## 5. Push → VPS без ручных действий (4–6 минут)

```bash
git log --oneline -1                              # короткий хеш коммита
# открыть https://github.com/AndreiShvets/aichallenge10/actions — зелёный запуск «w7t1 — ассистент по курсу»
# пять заданий: backend, web, mobile, images, deploy
ssh -i .ssh/id_ed25519 veai@157.22.189.108 'cd ~/course-assistant && docker compose ps'
# в колонке IMAGE те же образы, с тегом sha-<хеш коммита>
curl -s http://157.22.189.108/api/health | python3 -m json.tool | head -12
```

Для показа «вживую»: изменить любую строку в `w7t1/README.md`, закоммитить, запушить —
через ~5 минут в `docker compose ps` появится новый тег.

Рассказ: образ собран с тегом коммита, сервер только скачал его и перезапустил стек;
ключ GigaChat лежит только на сервере, в GitHub — только ключ выкладки.

## 6. Один и тот же запрос — из браузера и с телефона (2 минуты)

Вопрос «Что такое precached_prompt_tokens?» в браузере по адресу сервера и в приложении
на телефоне. Сравнить текст ответа, источник и `answered_by`.
На сервере видно, что пришли оба запроса (текст вопроса в журнал не пишется):

```bash
ssh -i .ssh/id_ed25519 veai@157.22.189.108 \
  'cd ~/course-assistant && docker compose logs --tail 6 backend'
```

## 7. Перезагрузка сервера — всё поднимается само (3 минуты)

```bash
ssh -i .ssh/id_ed25519 veai@157.22.189.108 'sudo reboot'
sleep 75
curl -s http://157.22.189.108/api/health | python3 -m json.tool | head -6   # снова "status": "ok"
ssh -i .ssh/id_ed25519 veai@157.22.189.108 'cd ~/course-assistant && docker compose ps'
```

Рассказ: `restart: unless-stopped` и включённый `docker.service`; модели уже в томе,
поэтому повторной загрузки 5 ГБ нет.

## 8. Облачный резерв (1 минута)

Вопрос по курсу, на котором локальная модель часто отказывается: «Каким символом отделяется
префикс сервера от имени инструмента в w4t5?». Локальная модель отвечает «не знаю», проверка
отмечает «отказ, хотя контекст найден», и вопрос уходит в облако — оно отвечает верно.

```bash
curl -s -X POST http://157.22.189.108/api/ask -H 'Content-Type: application/json' \
     -d '{"question":"Каким символом отделяется префикс сервера от имени инструмента в w4t5?"}' \
  | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d["answered_by"], d["cloud_failed"], d["local_attempts"], d["local_failures"], d["answer"])'
# cloud False 1 ['отказ, хотя контекст найден'] __
```

В браузере и в приложении это видно в карточке: «облако» и пояснение, почему локальная модель
не прошла проверку. Модель при нулевой температуре не детерминирована: иногда она отвечает
на этот вопрос сама — тогда в демо стоит повторить с вопросом «Какие температуры сравниваются в w1t4?».

