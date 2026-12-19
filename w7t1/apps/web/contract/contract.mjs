// Проверка контракта: живой бэкенд против openapi/openapi.yaml.
// Запуск: npm run contract -- http://127.0.0.1:8080
//
// Это вторая половина contract-first: клиенты генерируются из спецификации, а здесь та же
// спецификация сверяется с тем, что реально отдаёт сервер. Ответ, не прошедший схему, роняет сборку.
import Ajv from 'ajv';
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import yaml from 'yaml';

const HERE = dirname(fileURLToPath(import.meta.url));
const SPEC_PATH = resolve(HERE, '../../../openapi/openapi.yaml');
const base = (process.argv[2] || 'http://127.0.0.1:8080').replace(/\/+$/, '');

const spec = yaml.parse(readFileSync(SPEC_PATH, 'utf8'));
const ajv = new Ajv({ strict: false, allErrors: true });

/** Схема по имени из components; $ref внутри разрешаются на месте. Пустая строка — ответ верен. */
function schemaProblem(name, data) {
  const validate = ajv.compile({ ...spec.components.schemas[name], components: spec.components });
  return validate(data) ? '' : ajv.errorsText(validate.errors, { dataVar: 'ответ' });
}

const failures = [];
function check(name, ok, detail = '') {
  if (!ok) {
    failures.push(name);
  }
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
}

async function call(method, path, body) {
  try {
    const response = await fetch(base + path, {
      method,
      headers: body === undefined ? {} : { 'Content-Type': 'application/json' },
      body,
    });
    const text = await response.text();
    let data = null;
    try {
      data = JSON.parse(text);
    } catch {
      data = null;
    }
    return { status: response.status, data, text };
  } catch (error) {
    // Бэкенд не отвечает: дальше каждая проверка честно упадёт со статусом 0.
    console.error(`Не удалось обратиться к ${base}: ${error.message}`);
    return { status: 0, data: null, text: '' };
  }
}

function expectSchema(name, response, schema) {
  // Статус здесь не проверяется: у ошибки он по определению 4xx или 5xx, статус — отдельная проверка.
  const problem = schemaProblem(schema, response.data);
  check(`${name} соответствует схеме ${schema}`, !problem, problem);
}

const health = await call('GET', '/api/health');
check('GET /api/health → 200', health.status === 200, `статус ${health.status}`);
expectSchema('GET /api/health', health, 'Health');

const answer = await call('POST', '/api/ask', JSON.stringify({ question: 'Какой порт слушает сервер chain в w4t5?' }));
check('POST /api/ask → 200', answer.status === 200, `статус ${answer.status}`);
expectSchema('POST /api/ask', answer, 'Answer');
if (answer.data) {
  check('answered_by — одно из значений контракта', ['rules', 'local', 'cloud'].includes(answer.data.answered_by),
        `answered_by=${answer.data.answered_by}`);
  check('цитаты помечены признаком дословности',
        answer.data.sources.every((source) => typeof source.verified === 'boolean'),
        `источников: ${answer.data.sources.length}`);
  // Облако пробуют только после замечаний к локальному ответу. Если ответ в итоге локальный
  // и замечания есть — облако не ответило; если ответил облако — флаг сброшен.
  const escalationConsistent = answer.data.cloud_failed
    === (answer.data.answered_by === 'local' && answer.data.local_failures.length > 0);
  check('признак отказа облака согласован с автором ответа', escalationConsistent,
        `answered_by=${answer.data.answered_by}, cloud_failed=${answer.data.cloud_failed}, замечаний: ${answer.data.local_failures.length}`);
}
if (health.data) {
  check('версия в health совпадает со спецификацией', health.data.version === spec.info.version,
        `сервис: ${health.data.version}, спецификация: ${spec.info.version}`);
}

const short = await call('POST', '/api/ask', JSON.stringify({ question: 'а' }));
check('слишком короткий вопрос → 400', short.status === 400, `статус ${short.status}`);
expectSchema('ответ на короткий вопрос', short, 'Error');

const broken = await call('POST', '/api/ask', '{bad json');
check('тело не JSON → 400', broken.status === 400, `статус ${broken.status}`);
expectSchema('ответ на не-JSON', broken, 'Error');

const missing = await call('GET', '/api/nothing');
check('неизвестный путь → 404', missing.status === 404, `статус ${missing.status}`);
expectSchema('ответ на неизвестный путь', missing, 'Error');

let servedText = '';
let servedStatus = 0;
try {
  const served = await fetch(base + '/api/openapi.yaml');
  servedStatus = served.status;
  servedText = (await served.text()).replace(/\r\n/g, '\n');
} catch {
  servedStatus = 0;
}
check('GET /api/openapi.yaml отдаёт ту же спецификацию',
      servedStatus === 200 && servedText === readFileSync(SPEC_PATH, 'utf8').replace(/\r\n/g, '\n'));

console.log(failures.length ? `\nКонтракт нарушен: ${failures.length} проверок не прошло.` : '\nКонтракт соблюдён.');
process.exit(failures.length ? 1 : 0);
