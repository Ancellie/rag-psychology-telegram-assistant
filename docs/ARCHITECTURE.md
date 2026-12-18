# Архітектура проєкту

## 1. Загальний огляд

Проєкт складається з двох контурів, які наразі повністю зосереджені в директорії `data_prep/`:
1. **Офлайн-контур підготовки даних (Ingestion)** — потоково читає вихідні `.md` файли уроків, очищає транскрипти, нарізає їх на семантичні чанки, генерує L2-нормалізовані ембединги (`intfloat/multilingual-e5-large`) і зберігає локальні staging-артефакти `chunks.json` та `index.faiss`.
2. **Онлайн-контур RAG + Telegram-бот** — завантажує індекс FAISS, модель ембедингів і локальну LLM (`Qwen/Qwen3-8B`), збирає `RAGPipeline` і обслуговує текстові запити користувачів через `TelegramBot` (long polling).

Кореневий файл `main.py` наразі порожній (0 байт); поточна точка входу навмисно лишається в `data_prep/scripts/` (перенесення в корінь відкладено на пізніше).

---

## 2. Структура папок

```text
rag-psychology-telegram-assistant/
├── .env                          # Локальні секрети (не в git)
├── .env.example                  # Шаблон змінних оточення
├── .gitignore
├── AGENTS.md                     # Правила для агентів і розробників
├── README.md                     # Кореневий опис проєкту
├── main.py                       # Зарезервований під пізніше перенесення точки входу в корінь (0 байт)
├── requirements.txt              # Залежності (дублює data_prep/requirements.txt)
├── docs/
│   ├── ARCHITECTURE.md           # Архітектура, модулі, потік даних
│   ├── STATUS.md                 # Поточний стан, прогалини, відомі проблеми
│   └── TASKS.md                  # Пріоритезований план задач і покращень
└── data_prep/
    ├── README.md                 # Опис етапу підготовки даних
    ├── config.py                 # Єдина центральна конфігурація
    ├── requirements.txt          # Залежності пайплайну та бота
    ├── data/                     # Runtime-дані (відсутні в git, ігноруються .gitignore)
    │   ├── raw/                  # Вхідні .md файли уроків (очікує RAW_DIR)
    │   └── processed/            # Вихідні chunks.json та index.faiss
    ├── scripts/
    │   ├── analyze_chunks.py     # Статистика по data/processed/chunks.json
    │   ├── run_ingestion.py      # Запуск офлайн-інгестії
    │   ├── run_bot.py            # Запуск Telegram-бота
    │   ├── test_retrieval.py     # Smoke-тест Retriever
    │   ├── test_prompt_builder.py# Smoke-тест PromptBuilder
    │   ├── test_llm.py           # Smoke-тест LLM через get_llm()
    │   └── test_pipeline.py      # Smoke-тест повного RAGPipeline
    └── src/
        ├── __init__.py
        ├── app.py                # Точка композиції: build_application()
        ├── debug.py              # Централізоване дебаг-логування
        ├── loader.py             # Читання .md уроків -> RawLesson
        ├── cleaner.py            # Нормалізація тексту транскриптів
        ├── chunker.py            # Нарізка на чанки -> Chunk
        ├── embedder.py           # SentenceTransformer (passages & queries)
        ├── storage.py            # Читання/запис chunks.json та FAISS IndexFlatIP
        ├── bot/
        │   ├── __init__.py
        │   └── telegram_bot.py   # TelegramBot (python-telegram-bot)
        ├── llm/
        │   ├── __init__.py
        │   ├── client.py         # Абстрактний контракт BaseLLM
        │   ├── factory.py        # Фабрика get_llm(cfg) з лінивим імпортом
        │   ├── groq_llm.py       # GroqLLM (Groq Chat Completions API)
        │   ├── huggingface_llm.py# LocalHFModel (Transformers + CausalLM)
        │   ├── models.py         # Dataclass Answer
        │   └── quantization.py   # BitsAndBytesConfig (4bit / 8bit / none)
        ├── prompt/
        │   ├── __init__.py
        │   ├── builder.py        # PromptBuilder (збірка + ліміт токенів)
        │   ├── models.py         # Dataclass BuiltPrompt
        │   └── templates.py      # Тексти системного промпта та шаблонів
        ├── rag/
        │   ├── __init__.py
        │   └── pipeline.py       # RAGPipeline та build_default_pipeline()
        ├── retrieval/
        │   ├── __init__.py
        │   ├── models.py         # Dataclass RetrievedChunk
        │   └── retriever.py      # Retriever (пошук у FAISS + мапінг чанків)
        └── utils/
            ├── __init__.py
            └── device.py         # Єдина автодетекція пристрою: cuda > mps > cpu
```

---

## 3. Основні модулі

### Конфігурація та інфраструктура
- `data_prep/config.py` — завантажує `.env` через `load_dotenv()`, задає шляхи (`BASE_DIR`, `RAW_DIR`, `PROCESSED_DIR`, `CHUNKS_JSON_PATH`, `FAISS_INDEX_PATH`), параметри чанкінгу й `TOPIC_SHIFT_MARKERS` (EN/RU/UK), налаштування ембедера (`intfloat/multilingual-e5-large`, префікси `passage: ` / `query: `), `MAX_CONTEXT_TOKENS`, параметри провайдера й Groq (`LLM_PROVIDER`, `GROQ_API_KEY`, `GROQ_MODEL_NAME` з дефолтом `openai/gpt-oss-120b`, `GROQ_MAX_TOKENS = 2000`, `GROQ_TEMPERATURE`), параметри `LocalHFModel`, квантизацію, прапори `DEBUG*` (парсяться з `.env` через `_env_bool()`), `TELEGRAM_BOT_TOKEN` та `TELEGRAM_MAX_MESSAGE_LENGTH = 4096`.
- `data_prep/src/utils/device.py` — функція `auto_device()` повертає `"cuda"`, `"mps"` або `"cpu"`. Використовується і в `Embedder`, і в `LocalHFModel`.
- `data_prep/src/debug.py` — єдина точка форматування й фільтрації debug-виводу. Функція `is_enabled(cfg, *flag_names)` перевіряє майстер-перемикач `config.DEBUG` і точкові прапори (`DEBUG_RETRIEVAL`, `DEBUG_PROMPT`, `DEBUG_GENERATION`, `DEBUG_TIMINGS`, `DEBUG_BOT`). Використовує `TYPE_CHECKING`, щоб не створювати runtime-залежностей між шарами.
- `data_prep/src/app.py` — `build_application(cfg=config)` повертає готовий `RAGPipeline`, делегуючи ініціалізацію в `build_default_pipeline(cfg)`.

### Шар підготовки даних (Ingestion)
- `data_prep/src/loader.py` — читає `*.md` з `raw_dir`, витягує числовий префікс як `lesson_id` та формує `lesson_title` з імені файлу (коректно очищуючи номер із крапкою/дужкою та підтримуючи як пробільні назви на кшталт `1. Introduction - Goals & Fundamentals`, так і slug-імена на кшталт `042_defense-mechanisms`). Надає `load_markdown_files()` (список) і `iter_markdown_files()` (потоковий генератор `RawLesson`).
- `data_prep/src/cleaner.py` — `clean_text()` вирізає таймкоди й теги шуму (`[music]`, `[пауза]` тощо), зберігає подвійні переноси як межі абзаців, а одиничні переноси рядка субтитрів згортає у пробіл.
- `data_prep/src/chunker.py` — `build_chunks()` розбиває очищений текст на речення і формує об'єкти `Chunk`. Підрахунок токенів апроксимується кількістю слів (`len(text.split())`). Розрив чанку виконується за правилами: `topic_shift` (якщо речення починається з маркера із `TOPIC_SHIFT_MARKERS` і поточний чанк ≥ `MIN_CHUNK_TOKENS`), `token_limit` (`TARGET_CHUNK_TOKENS`) або `end_of_lesson`. Між сусідніми чанками зберігається overlap (`CHUNK_OVERLAP_TOKENS`), а прапор `new_sentence_added` захищає від зациклення на наддовгих реченнях.
- `data_prep/src/embedder.py` — клас `Embedder` обгортає `SentenceTransformer` (у `fp16` на `cuda`/`mps`), виконує L2-нормалізацію (`normalize_embeddings=True`) для косинусної подібності через inner product. Має методи `embed_passages_batched()`, `embed_passages()` (з префіксом `"passage: "`) та `embed_query()` (з префіксом `"query: "`).
- `data_prep/src/storage.py` — містить batch-функції (`save_chunks_json`, `save_faiss_index`, `load_chunks_json`) і потокові класи (`ChunkJsonWriter` як context manager, `FaissIndexBuilder` поверх `faiss.IndexFlatIP`). Обидва підходи формують ідентичні `chunks.json` та `index.faiss`.

### Шар пошуку (Retrieval)
- `data_prep/src/retrieval/models.py` — frozen dataclass `RetrievedChunk` (поля чанку + `similarity` і `rank`).
- `data_prep/src/retrieval/retriever.py` — клас `Retriever` завантажує `index.faiss` і `chunks.json` при ініціалізації, перевіряє `index.ntotal == len(chunks)`. Метод `search(query, top_k=None)` кодує запит через `embedder.embed_query()`, шукає у FAISS (відкидаючи padding-індекси `-1`), мапить результати в `RetrievedChunk` і викликає `debug_retrieval()`.

### Шар побудови промпта (Prompt)
- `data_prep/src/prompt/templates.py` — зберігає лише тексти: `SYSTEM_PROMPT_TEMPLATE` (інструкторський тон, сувора опора на контекст, відповідь мовою запиту, правила форматування під Telegram із короткими абзацами/простими списками без таблиць/`###`/`---` і вимога природної мови без кальок з автосубтитрів), `CONTEXT_CHUNK_TEMPLATE`, `CONTEXT_CHUNK_SEPARATOR` та `NO_CONTEXT_NOTICE`. *Узгоджена цільова політика*: за відсутності релевантного контексту дозволяти загальні знання LLM із явною позначкою, що відповідь виходить за межі курсу (ще не реалізовано в коді).
- `data_prep/src/prompt/models.py` — frozen dataclass `BuiltPrompt` (`system`, `context`, `user`, `chunks_used`, `truncated`).
- `data_prep/src/prompt/builder.py` — клас `PromptBuilder`. Якщо список чанків порожній, підставляє `NO_CONTEXT_NOTICE`. Інакше застосовує tail-drop відбір `_select_within_budget()` у порядку рангу: перший чанк включається завжди (навіть якщо перевищує `MAX_CONTEXT_TOKENS`), наступні додаються, поки сума `token_count` не перевищить бюджет. Викликає `debug_prompt()`.

### Шар LLM
- `data_prep/src/llm/models.py` — frozen dataclass `Answer` (`text`, `chunks_used`, `truncated`, `model_name`, `latency_seconds`, опційні `prompt_tokens` і `completion_tokens`).
- `data_prep/src/llm/client.py` — абстрактний клас `BaseLLM` з єдиним методом `generate(prompt: BuiltPrompt) -> Answer`.
- `data_prep/src/llm/quantization.py` — `build_quantization_config(cfg)` перетворює `HF_LLM_QUANTIZATION` (`"4bit"`, `"8bit"`, `"none"`) у `BitsAndBytesConfig` або `None`, обираючи `bfloat16` (якщо CUDA підтримує bf16) або `float16`.
- `data_prep/src/llm/huggingface_llm.py` — `LocalHFModel(BaseLLM)` завантажує `AutoTokenizer` та `AutoModelForCausalLM`, автодетектує `flash_attention_2` на CUDA (інакше стандартний attention), підтримує `quantization_config` з `device_map="auto"`, форматує повідомлення через `apply_chat_template(..., enable_thinking=...)`, запускає `model.generate()` під `torch.inference_mode()` і викликає `debug_generation()`.
- `data_prep/src/llm/groq_llm.py` — `GroqLLM(BaseLLM)` викликає `groq.Groq(...).chat.completions.create()` з тим самим форматом системного/користувацького повідомлень, заміряє `latency_seconds`, дістає `prompt_tokens`/`completion_tokens` із `usage` та викликає `debug_generation()`.
- `data_prep/src/llm/factory.py` — `get_llm(cfg=config)` повертає `BaseLLM` за `cfg.LLM_PROVIDER` (`"huggingface"` або `"groq"`). Імпорти конкретних бекендів виконуються ліниво всередині гілок, щоб при роботі через Groq на macOS не завантажувався `bitsandbytes`.

### Оркестрація та Telegram-інтерфейс
- `data_prep/src/rag/pipeline.py` — `RAGPipeline` приймає через конструктор `(retriever, prompt_builder, llm)` і в `answer(query, top_k=None)` оркеструє виклики та заміряє час етапів (`debug_timings`). `build_default_pipeline(cfg=config)` створює реальні `Embedder`, `Retriever`, `PromptBuilder` і `get_llm(cfg)`.
- `data_prep/src/bot/telegram_bot.py` — `TelegramBot(pipeline, token, max_message_length=4096)` валідує токен і ліміт довжини, будує `telegram.ext.Application`, реєструє `/start`, `/help` та текстовий обробник (`filters.TEXT & ~filters.COMMAND`; нетекстові апдейти ігноруються). Поки `asyncio.to_thread(self.pipeline.answer, text)` виконує синхронний RAG, фонова задача `_keep_typing` оновлює `ChatAction.TYPING` кожні 4 секунди. Відповідь проходить через `normalize_for_telegram()`, `split_message()` (по абзацах -> рядках -> словах -> жорсткому зрізу до `max_message_length`) та `render_telegram_html()` із відправкою через `ParseMode.HTML` і fallback у `render_telegram_plain()` при `BadRequest`. Логування виконується через `debug.debug_bot_*` без виводу повного тексту.

### Скрипти (`data_prep/scripts/`)
- `run_ingestion.py` — потокова інгестія з `StageTimer` та пропуском помилкових уроків.
- `run_bot.py` — викликає `build_application()`, створює `TelegramBot` і запускає `bot.run()`.
- `analyze_chunks.py` — друкує зведену статистику токенів і `boundary_reason` з `../data/processed/chunks.json`.
- `test_retrieval.py`, `test_prompt_builder.py`, `test_llm.py`, `test_pipeline.py` — ручні smoke-скрипти для перевірки окремих шарів та інтеграції.

---

## 4. Зв'язки між модулями та контракти

Кожен шар спілкується з сусіднім лише через незмінні dataclasses, не знаючи про внутрішню реалізацію інших шарів:

| Відправник | Контракт | Отримувач |
|---|---|---|
| `loader.py` | `RawLesson` | `run_ingestion.py` -> `cleaner.py`, `chunker.py` |
| `chunker.py` | `list[Chunk]` | `run_ingestion.py` -> `embedder.py`, `storage.py` |
| `storage.py` | `chunks.json` + `index.faiss` | `Retriever` |
| `Retriever.search()` | `list[RetrievedChunk]` | `PromptBuilder.build()` |
| `PromptBuilder.build()` | `BuiltPrompt` | `BaseLLM.generate()` |
| `BaseLLM.generate()` | `Answer` | `RAGPipeline.answer()` -> `TelegramBot` |

```mermaid
flowchart TD
    RunBot["scripts/run_bot.py"] --> App["src/app.py: build_application()"]
    RunBot --> Bot["src/bot/telegram_bot.py: TelegramBot"]
    App --> PipelineFactory["src/rag/pipeline.py: build_default_pipeline()"]
    PipelineFactory --> Embedder["src/embedder.py: Embedder"]
    PipelineFactory --> Retriever["src/retrieval/retriever.py: Retriever"]
    PipelineFactory --> Builder["src/prompt/builder.py: PromptBuilder"]
    PipelineFactory --> LLMFactory["src/llm/factory.py: get_llm()"]
    Retriever --> Embedder
    Retriever --> Storage["src/storage.py + FAISS / chunks.json"]
    Builder --> Templates["src/prompt/templates.py"]
    LLMFactory --> Quant["src/llm/quantization.py"]
    LLMFactory --> HF["src/llm/huggingface_llm.py: LocalHFModel"]
    LLMFactory --> Groq["src/llm/groq_llm.py: GroqLLM"]
    HF -.->|implements| BaseLLM["src/llm/client.py: BaseLLM"]
    Groq -.->|implements| BaseLLM
    Embedder --> Device["src/utils/device.py: auto_device()"]
    HF --> Device
    Bot --> Pipeline["src/rag/pipeline.py: RAGPipeline"]
    Pipeline --> Retriever
    Pipeline --> Builder
    Pipeline --> BaseLLM
    Retriever -.-> Debug["src/debug.py"]
    Builder -.-> Debug
    HF -.-> Debug
    Groq -.-> Debug
    Pipeline -.-> Debug
    Bot -.-> Debug
```

---

## 5. Потоки даних

### Потік 1: Офлайн-інгестія (`data_prep/scripts/run_ingestion.py`)
1. `Embedder` завантажує `intfloat/multilingual-e5-large` на `auto_device()`.
2. `iter_markdown_files(config.RAW_DIR)` потоково видає по одному `RawLesson` (у пам'яті не тримається весь корпус).
3. Для кожного уроку `process_lesson()` виконує:
   - `clean_text(lesson.raw_text)` -> очищений текст;
   - `build_chunks(...)` -> `list[Chunk]`;
   - `embedder.embed_passages([c.text for c in chunks])` -> `np.ndarray` (`float32`, нормалізовані вектори з префіксом `"passage: "`);
   - `ChunkJsonWriter.write_chunks(chunks)` дописує об'єкти в JSON-масив `data/processed/chunks.json`;
   - `FaissIndexBuilder.add(embeddings)` додає вектори у `faiss.IndexFlatIP`.
4. Помилка на окремому уроці логується в `failed_lessons` і пропускається, не зупиняючи інгестію.
5. Після завершення циклу `faiss_builder.save()` записує `data/processed/index.faiss`, а `ChunkJsonWriter.__exit__` гарантовано закриває JSON-масив.

### Потік 2: Онлайн-обробка запиту в Telegram (`data_prep/scripts/run_bot.py`)

```mermaid
sequenceDiagram
    actor User as Користувач Telegram
    participant Bot as TelegramBot
    participant Pipe as RAGPipeline
    participant Ret as Retriever + FAISS
    participant PB as PromptBuilder
    participant LLM as LocalHFModel (BaseLLM)

    User->>Bot: Текстове повідомлення
    Bot->>Bot: _keep_typing() кожні 4с
    Bot->>Pipe: asyncio.to_thread(pipeline.answer, text)
    Pipe->>Ret: search(query, top_k=5)
    Ret->>Ret: embed_query("query: " + query) + FAISS search
    Ret-->>Pipe: list[RetrievedChunk]
    Pipe->>PB: build(query, retrieved_chunks)
    PB-->>Pipe: BuiltPrompt (budget <= 3000 слів)
    Pipe->>LLM: generate(BuiltPrompt)
    LLM-->>Pipe: Answer (text, tokens, latency)
    Pipe-->>Bot: Answer
    Bot->>Bot: скасування _keep_typing(), нормалізація + split_message() + HTML
    Bot-->>User: reply_text / send_message (HTML, fallback plain text)
```

- При старті `run_bot.py` викликає `build_application()`, що ініціалізує всі важкі моделі один раз, і запускає `TelegramBot.run()`.
- Якщо під час `pipeline.answer()` виникає виняток, `TelegramBot` логує його через `debug_bot_error()` і відповідає користувачу `GENERIC_ERROR_MESSAGE`.
