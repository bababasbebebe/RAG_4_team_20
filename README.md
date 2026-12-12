# Подготовка документов и поиск по ним

Превращает папку `.docx` во фрагменты, отчёт о качестве данных и адаптер РуВики,
и ранжирует фрагменты по вопросу. Набор документов задаётся конфигом, код при смене не меняется.

## Архитектура

```
src/ragkb/contracts.py          Block / Document / Chunk (поля has_table, section_index),
                                check_chunks, read_jsonl / write_jsonl — контракт файла фрагментов
src/ragkb/normalize.py          clean_text, маркеры [страница N], оглавления, junk_ratio,
                                find_boilerplate, split_sentences
src/ragkb/tokenize.py           стемминг snowball, стоп-слова, слова-обёртки, same_term (префикс 5)
src/ragkb/synonyms.py           31 тема, 78 основ; DEFAULT, load_groups, общие слова не расширяются
src/ragkb/chunking.py           join_wrapped (снап по предложениям), чанкинг по разделам,
                                breadcrumb, page = страница первого блока, склейка хвостов
src/ragkb/config.py             YAML + ${VAR} + приведение типов, строгие ключи,
                                load_env_file, MAX_EXTERNAL_TIMEOUT_S = 5
src/ragkb/reporting.py          default_corpus, build_config, accounting, summary, checks,
                                report_markdown, synthetic_corpus — общее для CLI и демо
src/ragkb/display.py            подписи консоли: page_label, fragments, short_detail
src/ragkb/ingest/loaders.py     LOADERS: docx, txt, md; content control w:sdt, объединённые ячейки
src/ragkb/ingest/pipeline.py    файлы -> документы -> дедуп (identical_copies) -> near-dup ->
                                фрагменты -> отчёт, save_artifacts
src/ragkb/search/text.py        разбор вопроса, синонимы, дословные цитаты;
                                LOCAL_COVERAGE 0.5, LOCAL_MIN_MATCHED 2, SYNONYM_LIMIT 2
src/ragkb/search/lexical.py     BM25 по основам (K1 1.2, B 0.6), Query, Hit, min_matched, diagnose
src/ragkb/search/ngrams.py      вторая нога: BM25 по символьным 4-граммам (K1 1.4, B 0.4,
                                MIN_GRAM_SHARE 0.35)
src/ragkb/search/engine.py      две ноги, слияние RRF (RRF_K 60, POOL 50), режимы bm25|ngram|hybrid
src/ragkb/search/metrics.py     recall@1/3/5, MRR, nDCG, bootstrap_ci, paired_ci (seed 42)
src/ragkb/external/query.py     вопрос -> запросы: content_words, entities, search_phrases
src/ragkb/external/settings.py  политика: YAML + EXTERNAL_*, replace() -> повторная валидация
src/ragkb/external/base.py      ExternalPassage, ExternalStatus
src/ragkb/external/wiki.py      MediaWiki: релевантность, confidence, breaker, дедлайн, кэш 256
scripts/ingest_cli.py           build | validate | external | smoke
scripts/inspect_cli.py          docs | show | chunk | find | stats | check
scripts/check_question.py       ручная проверка: ранжирование -> покрытие -> РуВики
scripts/search_eval.py          метрики и сравнение с baseline BM25, парный bootstrap
scripts/make_questions.py       генератор вопросов по фактам корпуса
scripts/validate_questions.py   проверка карточек: цитата, документ, страница
scripts/demo.py                 самопроверка 7 сценариев без GPU и LLM
configs/                        dataset_a.yaml, dataset_b.yaml — отличаются путями
eval/                           questions_manual.json (24) + questions_blind.json (24)
tests/                          13 файлов, 186 тестов
```

## Что отдаётся дальше

`ingest_cli.py build` пишет в `out/<корпус>/`:

| файл | назначение | поля |
|---|---|---|
| `index/chunks.jsonl` | вход поискового индекса: по этим строкам строится индекс и берутся цитаты | `chunk_id`, `doc_id`, `title`, `topic`, `section`, `page`, `order`, `n_chars`, `breadcrumb`, `text` |
| `documents.jsonl` | паспорт документа для ссылок на источник и отчётов | `doc_id`, `title`, `topic`, `path`, `source_format`, `ocr`, `sha256`, `n_chars`, `n_blocks` |
| `ingest_report.json` | качество корпуса и проблемные файлы для страницы проверки | `n_files_found`, `n_documents`, `n_chunks`, `load_errors`, `unsupported_files`, `empty_documents`, `short_documents`, `duplicates`, `identical_copies`, `near_duplicates`, `quality`, `topics`, `elapsed_s` |

`chunk_id` уникален, `doc_id` - имя файла без расширения, `page` - страница
первого блока фрагмента (фрагмент может занимать несколько страниц) или `null`,
если в документе не было маркеров `[страница N]`. `breadcrumb` - заголовочный
путь документа отдельным полем: в `text` он не входит, иначе каждый фрагмент
получал бы ~170 символов служебного шума — но в обе ноги поиска он входит наравне
с текстом. Состав полей фиксирован: по нему строятся индекс, цитаты и ссылки.

Размер фрагмента не превышает `max_chars` (по умолчанию 1900) при любом
`overlap_chars`, включая склейку коротких хвостов внутри раздела; неверные
значения размеров (`0`, `target_chars > max_chars`, `overlap_chars` больше
половины `max_chars`) отклоняются при загрузке конфига, а не урезаются молча.

Внешний источник отдаёт один объект на вопрос; решение «хватает ли данных»
принимает вызывающий код по `confidence`:

```python
from ragkb.external.settings import external_config
from ragkb.external.wiki import WikiSource

status = WikiSource(external_config()).search(question, k=2)
# status.status -> ok | disabled | unavailable | timeout | empty | not_needed
# status.confidence, status.confidence_label, status.query_used, status.passages
```

Первые четыре статуса совпадают с `external_source.status` контракта. `empty`
(статей по теме нет) и `not_needed` (наружу не ходили) — внутренние: в ответе `/ask`
их переводит слой ответа.

## Поиск

Режим по умолчанию — `bm25`. Это baseline, и он же отдаётся по умолчанию, потому
что гибрид на закрытом блоке вопросов выигрыша не показал (числа ниже).

```python
from ragkb.search import SearchEngine

engine = SearchEngine.load("out/dataset_a/index/chunks.jsonl")
query, hits, positions = engine.search("какие требования к паролям")            # bm25
query, hits, positions = engine.search("какие требования к паролям", mode="hybrid", k=5)
found, reason = engine.diagnose(engine.rank("какие требования к паролям"), hits)
# hits[0].chunk, hits[0].excerpt, hits[0].page — дословная цитата и адрес источника
```

Режимы: `bm25` (только слова, по умолчанию), `ngram` (только символьные 4-граммы),
`hybrid` (обе ноги и слияние RRF при `k=60`). `ngram` добавляет устойчивость
к опечаткам и словоформам, но сам по себе слабее обеих альтернатив; смысл только
в паре. Счёт в `hybrid` — вес RRF, поэтому числа между режимами не сравнимы,
сравнивать можно порядок. Порог вердикта «ответ в базе есть» — покрытие 0.5
по содержательным словам.

## Оценка ранжирования

```bat
.venv\Scripts\python.exe scripts\search_eval.py --questions eval\questions_manual.json
.venv\Scripts\python.exe scripts\search_eval.py --questions eval\questions_blind.json
.venv\Scripts\python.exe scripts\search_eval.py --json-out out\search_report.json
```

Глубина считается в **документах** после дедупликации фрагментов, пул 10
документов. BM25 — baseline, остальные режимы сравниваются с ним парным
bootstrap по вопросам (95% CI, 1000 пересэмплирований, seed 42).

Ручной набор, публичная часть (19 вопросов с эталоном):

```text
режим    recall@1   recall@3   recall@5   MRR     nDCG
bm25     0.500      0.816      0.816      0.708   0.738
ngram    0.553      0.763      0.763      0.708   0.727
hybrid   0.605      0.868      0.868      0.769   0.800
```

Слепой блок (20 вопросов, не использовался для выбора режима):

```text
режим    recall@1   recall@3   recall@5   MRR     nDCG
bm25     0.775      0.850      0.850      0.875   0.854
ngram    0.725      0.825      0.825      0.838   0.826
hybrid   0.725      0.875      0.875      0.850   0.845
```

Гибрид против baseline на слепом блоке: `recall@1 -0.050 [-0.150; +0.000]`,
`mrr -0.025 [-0.075; +0.000]`, `recall@3 +0.025 [+0.000; +0.075]`. Ни одна разница
не значима: шаг на 20 вопросах — 0.05, любая дельта укладывается в один-два вопроса.

## Вердикт «есть ли ответ» и словарь тем

`LOCAL_COVERAGE = 0.5` и `LOCAL_MIN_MATCHED = 2` (`src/ragkb/search/text.py`)
общие для `/ask` и для ручного `check_question.py`. Одной доли мало: при двух
терминах «1 из 2» — это 0.50, нужно минимум два совпавших термина.

`src/ragkb/synonyms.py` — словарь 31 темы («уволиться» ↔ «увольнение»,
«зарплата» ↔ «оплата труда»). Он включается **только вторым проходом**, когда
точные слова ответа не дали: в общем счёте расширение роняет `recall@1` на слепом
блоке с 0.775 до 0.650.

Почему по умолчанию все равно `bm25`: на данных, которых мы не видели,
одна нога надёжнее двух. Вторая нога полезна выборочно и это измерено — по стратам
она выигрывает на `table_only` (recall@1 0.50 → 1.00) и `single_fact` (0.83 → 0.90),
но проигрывает на `paraphrase` (0.58 → 0.33), где короткий запрос из 2–3 слов даёт
символьной ноге случайные совпадения. Гибрид остаётся как измеренная альтернатива
и включается флагом `mode="hybrid"`.

## Команды

| файл | что делает |
|---|---|
| `setup.bat` | создаёт `.venv`, ставит зависимости и `pytest` (нужен `demo.bat`) |
| `demo.bat` | тесты, сборка корпуса, проверки приёмки, демонстрация |
| `check.bat` | ручная проверка вопроса: ранжирование по базе со score и покрытием, при отсутствии ответа РуВики |
| `ext.bat` | один запрос к внешнему источнику |
| `swap.bat` | собирает индекс по другому корпусу и проверяет его |

## Ручная проверка вопроса

```
check.bat "Какие требования к паролям?"                 -> сценарий 1: ответ есть в базе
check.bat "Что такое фотосинтез?"                       -> сценарий 2: в базе нет, идём в РуВики
check.bat "Что такое фотосинтез?" --base-url http://127.0.0.1:1   -> сбой РуВики, код 1
check.bat "отпуск" --mode hybrid --top 3                -> тот же вопрос в режиме прототипа
check.bat                                               -> интерактивный режим
```

Фрагменты ранжирует `ragkb.search`: по умолчанию `bm25` (baseline), `--mode hybrid`
включает прототип. У каждого фрагмента печатается score с разложением по словам
(в гибриде - места в обеих ногах) и покрытие: доля слов вопроса в тексте фрагмента.
Вердикт «в базе есть» ставится по покрытию лучшего фрагмента, не меньше 0.5, а не по
score: score BM25 не нормирован и на другом корпусе один порог по нему не сработает.
При отрицательном вердикте тот же вопрос уходит в РуВики, если она включена
(`EXTERNAL_ENABLED` или `--external`; `--no-external` выключает). Наружу отправляется
только текст вопроса. Сбой источника печатается статусом, работа не прерывается.

Команды интерактивного режима:

| команда | что делает |
|---|---|
| `:mode bm25` / `:mode hybrid` | режим ранжирования; последний вопрос пересчитывается сразу |
| `:top N` | сколько фрагментов показывать, 1-20 |
| `:show N` | полный текст N-го фрагмента последнего ответа |
| `:ext` | РуВики вкл/выкл |
| `:docs` | список документов |
| `:help`, `:quit` | подсказка, выход |

Коды возврата: 0 - ответ есть в базе или внешний источник ответил,
1 - ни в базе, ни во внешнем источнике, 2 - неверный ввод.

## Другой корпус (Dataset B)

```bat
swap.bat C:\path\to\Dataset_B\documents
```

То же через CLI, если нужен свой каталог вывода:

```bat
.venv\Scripts\python.exe scripts\ingest_cli.py build --config configs\dataset_b.yaml --out out\dataset_b
.venv\Scripts\python.exe scripts\ingest_cli.py validate --report out\dataset_b\ingest_report.json
```

Манифест читается в `utf-8-sig`, битая строка манифеста попадает в `load_errors`
с номером строки и не прерывает прогон. Без манифеста `doc_id` берётся из имени
файла, битые и пустые файлы попадают в `load_errors`, файлы незнакомого формата -
в `unsupported_files`, прогон не прерывается. Два файла с одинаковым именем в разных
папках дают одинаковый `doc_id` — прогон останавливается с `doc_id collision`,
лечится `dataset.id_from: relpath`. Побайтная копия под другим именем индексируется
как отдельный документ (её `doc_id` ищет приёмка) и перечисляется в `identical_copies`;
выбрасывается только повтор с тем же `doc_id`.

## Переменные окружения

Значения берутся из окружения процесса, а если переменной там нет — из `.env` в корне
проекта. Заданная в окружении переменная главнее файла.

| переменная | что делает |
|---|---|
| `DATA_DIR` | папка с `.docx`; подставляется в `configs/*.yaml` и используется `build` без `--config` |
| `INDEX_DIR` | куда `build` пишет индекс, если не задан `--out` |
| `EXTERNAL_ENABLED` | `true` / `false` — включить внешний источник |
| `EXTERNAL_BASE_URL` | адрес MediaWiki API; `http://127.0.0.1:1` — сбой для проверки |
| `EXTERNAL_TIMEOUT_SEC` | бюджет на весь запрос; больше 5 с урезается до 5 по контракту |
| `RAG_MANIFEST_PATH` | необязательный `manifest.jsonl` для YAML-конфига |

`PORT`, `LLM_*`, `MODELS_DIR` перечислены в `.env.example` для сервиса, эта часть их не читает.

Коды возврата `build`: 0 — готово, 2 — неверный ввод (нет папки, нет читаемых
документов, неверные размеры в конфиге); трейсбека в этих случаях нет.

## Ограничения

- Таблицы индексируются плоским текстом через `|`; структура ячеек не восстанавливается.
- Перенос слога на стыке абзацев склеивается только у кириллического слова в нижнем
  регистре; диапазоны (`5.2.1-5.2.4`), аббревиатуры и латиница сохраняют дефис.
  Составное слово, разорванное ровно на дефисе (`санаторно-курортного`), склеивается
  без дефиса: отличить его от переноса слога можно только по словарю.
- В корпусе один заголовок на документ, поэтому раздел совпадает с его названием
  и `breadcrumb` выглядит как «документ › документ».
- Номер страницы есть только там, где были маркеры `[страница N]`, иначе `null`.
- Кэш внешнего источника живёт в памяти процесса: 900 с, не больше 256 записей,
  breaker после 3 сбоев, дедлайн 5 с на весь запрос. `cache_max_entries: 0`
  выключает кэш, `timeout_s <= 0` отклоняется, больше 5 с — урезается до 5.
- Шаблонные фразы ищутся только на корпусе из трёх и более документов
  (`ingest.boilerplate_min_documents`): на меньшем «повторяется везде» и
  «содержательное» неразличимы.
- Объединённая ячейка таблицы попадает в текст один раз, а не по числу колонок.
- Поддерживаются `.docx` и `.txt`/`.md`, т.к. на них держатся `smoke` и тесты битых
  файлов. Остальные форматы попадают в `unsupported_files`.
- Индекс строится в памяти при старте: ~5.2 с на 1434 фрагментах. Кэша на диск нет,
  чтобы не держать второй формат рядом с `chunks.jsonl`.
