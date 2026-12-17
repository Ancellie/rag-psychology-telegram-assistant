# AGENTS.md

## Обов'язкові правила роботи з документацією
- **Перед задачею прочитай [docs/STATUS.md](docs/STATUS.md).**
- **Після задачі онови [docs/STATUS.md](docs/STATUS.md), а якщо змінилася структура, то й [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).**
- Детальна архітектура: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Поточний стан і відомі проблеми: [docs/STATUS.md](docs/STATUS.md)

## Що робить проєкт
RAG-асистент у Telegram для відповідей на питання за матеріалами платного курсу психології (243 уроки у вигляді plain-text/транскриптів `.md`). Увесь робочий код і точка входу зараз залишаються в `data_prep/` (перенесення в корінь відкладено на пізніше): офлайн-інгестія уроків і онлайн-бот (`TelegramBot` -> `RAGPipeline`).

## Стек
- **Python / середовище**: macOS, Python `3.14.7` (локальний `.venv` уже на `3.14.7`, залежності ще не встановлено).
- **Embeddings**: `sentence-transformers` (`intfloat/multilingual-e5-large`), `torch`, `numpy`.
- **Vector Index**: `faiss-cpu` (`IndexFlatIP`, локальний staging у `data_prep/data/processed/`).
- **LLM**: локальний Hugging Face `transformers` (`Qwen/Qwen3-8B`), `accelerate`, `bitsandbytes` (`4bit` NF4 у `config.py` наразі під CUDA — потребуватиме адаптації під Mac), опційний `flash-attn`.
- **Telegram**: `python-telegram-bot` (long polling).
- **Конфіг**: `python-dotenv` (додано в `requirements.txt` і `data_prep/requirements.txt`).

## Команди запуску й перевірки
Точка входу навмисно лишається в `data_prep/`; усі скрипти додають `data_prep/` до `sys.path` і запускаються з `data_prep/`:
- Інгестія уроків (потрібні `.md` у `data_prep/data/raw/`):
  `cd data_prep && python scripts/run_ingestion.py`
- Аналіз чанків (відносний шлях `../data/processed/chunks.json` від CWD):
  `cd data_prep/scripts && python analyze_chunks.py`
- Запуск бота (потрібен `TELEGRAM_BOT_TOKEN` у `.env` і файли `chunks.json`, `index.faiss`):
  `cd data_prep && python scripts/run_bot.py`
- **Автотестів (`pytest`/`unittest`) немає.** Є ручні smoke-скрипти (потребують моделей/індексу):
  - `cd data_prep && python scripts/test_retrieval.py`
  - `cd data_prep && python scripts/test_prompt_builder.py`
  - `cd data_prep && python scripts/test_llm.py`
  - `cd data_prep && python scripts/test_pipeline.py`

## Домовленості в коді
- Усі константи й параметри моделей/шляхів — лише в `data_prep/config.py`.
- Чітка ізоляція шарів і DI через конструктори; між шарами передаються frozen/typed dataclasses (`RawLesson`, `Chunk`, `RetrievedChunk`, `BuiltPrompt`, `Answer`).
- Поза `data_prep/src/llm/` не імпортувати конкретні LLM-реалізації (`LocalHFModel`) — використовувати тільки `BaseLLM` та `get_llm()`.
- Тексти промптів живуть лише в `data_prep/src/prompt/templates.py`, логіка збірки й лімітів — у `data_prep/src/prompt/builder.py`. Цільова політика без контексту — дозволяти загальні знання LLM із явною позначкою (у коді ще не реалізовано).
- Увесь debug-вивід і перевірка прапорів `DEBUG*` — лише через `data_prep/src/debug.py`; бот логує лише `chat_id`, довжину та прев'ю (до 80 символів).
- Вибір пристрою (`cuda` > `mps` > `cpu`) — лише через `data_prep/src/utils/device.py:auto_device()`.
- Фронтенди ініціалізують пайплайн через `data_prep/src/app.py:build_application()`.

## Що не можна чіпати
- **`.env`**: не читати секрети в документацію, не комітити, не виводити в логи.
- **Матеріали курсу** (`data_prep/data/raw/`, `chunks.json`, `index.faiss`): комерційний контент — не комітити й не розповсюджувати (покрито правилами в `.gitignore`).
- **Межі шарів**: `TelegramBot` не має знати про `Retriever`/`LLM`/`FAISS`; `RAGPipeline` не має залежати від конкретного LLM-бекенду.
- **Порожній `main.py`** (має локальну незакомічену зміну): не чіпати до пізнішого перенесення точки входу в корінь.
