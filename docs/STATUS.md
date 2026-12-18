# Статус проєкту

Останнє оновлення: після завершення **Етапу 1** та **Етапу 3** із [docs/TASKS.md](TASKS.md) (якість відповідей у Telegram, чистота даних і техборг на Mac, Apple M5, Python `3.14.7`).

---

## Поточний фокус

Завершено **Етап 1** (якість і читабельність відповідей у Telegram) та **Етап 3** (чистота даних і техборг): виправлено парсинг `lesson_title` у `loader.py` і оновлено всі 1714 записів у `chunks.json` без переіндексації FAISS, прибрано `FutureWarning` у `embedder.py` через `get_embedding_dimension()`, а всі прапори `DEBUG*` переведено на керування через `.env`. Наступний крок — **Етап 2** у [docs/TASKS.md](TASKS.md).

## Прийняті рішення

1. **Точка входу**: робочі скрипти залишаються в `data_prep/` (`scripts/run_bot.py`, `scripts/run_ingestion.py`); перенесення в корінь (`main.py`) — пізніше.
2. **Політика без релевантного контексту**: дозволяти загальні знання LLM із явною позначкою для користувача, що інформація не з матеріалів курсу *(поки не реалізовано в коді)*.
3. **Цільове середовище**: бот запускається на **macOS**, **Python `3.14.7`** (на Apple M5 з `mps` для ембедингів і Groq API для LLM).
4. **Базова інфраструктура**: виправлено `.gitignore` (покрито `data_prep/data/`), додано `python-dotenv` і `groq` у `requirements.txt` і `data_prep/requirements.txt`.

---

## 1. Що готово

- **Офлайн-пайплайн і зібрана база знань (`data_prep/`)**:
  - `src/loader.py`, `src/cleaner.py`, `src/chunker.py`, `src/embedder.py`, `src/storage.py`, `scripts/run_ingestion.py`, `scripts/analyze_chunks.py`.
  - Інгестію виконано успішно (`run_ingestion.py` на Apple M5 MPS): оброблено **243** файли уроків (`0` помилок, один файл `9. ...md` має 0 байт -> 0 чанків), створено **1714** чанків у `data_prep/data/processed/chunks.json` та індекс `index.faiss` за `101.3 s` (середній розмір чанку — `348.81` слів, медіана — `373`).
  - Виправлено `_derive_title_from_filename()` у `src/loader.py` (коректна підтримка нумерованих назв із крапкою/дужкою та slug-імен) і оновлено `lesson_title` у всіх **1714** записах `chunks.json`; у `src/embedder.py` замінено `get_sentence_embedding_dimension()` на `get_embedding_dimension()` (без `FutureWarning`).
  - У `config.py` (та `.env.example`) додано `_env_bool()` для керування `DEBUG` і покроковими прапорами `DEBUG_*` через `.env`.
- **Шар пошуку (`data_prep/src/retrieval/`)**:
  - `Retriever` завантажує `index.faiss` і `chunks.json`, перевіряє `ntotal == len(chunks)` і повертає `list[RetrievedChunk]`.
- **Шар побудови промпта (`data_prep/src/prompt/`)**:
  - `PromptBuilder`, `BuiltPrompt` і шаблони в `templates.py` з контролем бюджету (`MAX_CONTEXT_TOKENS = 3000`, tail-drop усічення, top-1 чанк включається завжди), інструкціями під Telegram-форматування (короткі абзаци, прості списки, заборона таблиць/`###`/`---`) та адаптацією огріхів автосубтитрів у природну мову.
- **LLM-шар (`data_prep/src/llm/`)**:
  - Інтерфейс `BaseLLM`, контракт `Answer`, фабрика `get_llm()` з лінивим імпортом бекендів.
  - **`GroqLLM`** (`groq_llm.py`) — підключено й перевірено (дефолтна модель `openai/gpt-oss-120b`, `GROQ_MAX_TOKENS = 2000`; live smoke-тест українського запиту завершився за `2.06 s` при `823` completion tokens без обрізання).
  - `LocalHFModel` (`huggingface_llm.py`) і `quantization.py` — доступні як локальний бекенд для машин із CUDA GPU.
- **RAG-оркестрація, дебаг і Telegram-бот**:
  - `RAGPipeline`, `build_default_pipeline()`, `src/app.py:build_application()`, `src/debug.py`.
  - `TelegramBot` (`src/bot/telegram_bot.py`) і `scripts/run_bot.py` — перевірено ініціалізацію з `.env` (`TELEGRAM_BOT_TOKEN` + `GROQ_API_KEY`); для стійкості при старті додано `bootstrap_retries=5` та таймаути `15s`/`30s`, нормалізацію Markdown (`normalize_for_telegram`), розбиття довгих відповідей (`split_message`, `TELEGRAM_MAX_MESSAGE_LENGTH = 4096`) і безпечний HTML-рендеринг (`render_telegram_html`) із fallback у plain text (`render_telegram_plain`) при `BadRequest`.
- **Середовище `.venv` (Python `3.14.7`)**:
  - Встановлено `torch 2.15.0` (`mps: True`), `faiss-cpu 1.16.1`, `sentence-transformers 6.3.0`, `python-telegram-bot`, `python-dotenv`, `groq 1.7.0`.

---

## 2. Що не готово / відкладено

- **Fallback на загальні знання з позначкою**: промпти в `templates.py` досі суворо забороняють зовнішні знання, а `Retriever.search()` не має порогу схожості (`similarity threshold`) для детекції нерелевантного контексту.
- **Перенесення точки входу в корінь (`main.py`)**: відкладено; зараз `main.py` порожній, а запуск іде з `data_prep/scripts/run_bot.py`.
- **Автоматизовані тести та CI**: немає `pytest`/`unittest` із моками/фейками (хоча DI у конструкторах уже підготовлено під них).
- **Production векторна БД (Qdrant)**: відкладено — працює локальний FAISS (`IndexFlatIP`).
- **Інші LLM-провайдери** (OpenAI / Ollama): архітектурно підтримані через `BaseLLM`, але в `get_llm()` реалізовано лише `"huggingface"` та `"groq"`.
- **Пам'ять діалогу (multi-turn)**, **інші фронтенди** (CLI / FastAPI / Discord), **стрімінг генерації**, **цитування уроків у відповіді бота** та **точний підрахунок токенів через токенізатор** — не реалізовано.

---

## 3. Відомі проблеми та розбіжності в коді

1. **Назва моделі в `.env` (потрібна правка користувача)**
   - При тестуванні з поточним `.env` модель `qwen/qwen3-32b` повернула HTTP 404 (`model_not_found`). Для цього Groq-акаунта доступні чат-моделі: `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `allam-2-7b`.
2. **Не реалізовано цільову поведінку без контексту та поріг схожості**
   - `Retriever.search()` завжди повертає до `top_k` чанків незалежно від `similarity`.
   - `SYSTEM_PROMPT_TEMPLATE` і `NO_CONTEXT_NOTICE` у `data_prep/src/prompt/templates.py` все ще суворо забороняють зовнішні знання замість узгодженої відповіді із загальних знань із позначкою.
3. **Локальний HF-бекенд (`LLM_PROVIDER=huggingface`) лишається CUDA-орієнтованим**
   - При роботі через `LLM_PROVIDER=groq` Mac працює без `bitsandbytes` (завдяки лінивому імпорту в `factory.py`). Локальний режим `huggingface` із `HF_LLM_QUANTIZATION = "4bit"` у `config.py` надалі потребуватиме CUDA GPU або адаптації під macOS.
4. **Залежності в `requirements.txt`**
   - `transformers` імпортується напряму в `huggingface_llm.py` / `quantization.py`, але не зазначений явно (іде транзитивно через `sentence-transformers`); `python-telegram-bot`, `python-dotenv`, `groq` без зафіксованих версій; кореневий `requirements.txt` дублює `data_prep/requirements.txt`.
5. **Конкурентний доступ у `TelegramBot`**
   - `_handle_message()` викликає `asyncio.to_thread(self.pipeline.answer, text)` без черги/`Lock` (для Groq безпечніше, ніж для локального PyTorch, але варто враховувати rate limits API). Розбиття відповідей понад `4096` символів уже реалізовано.
6. **Крихкі місця у скриптах та імпортах**
   - `data_prep/scripts/analyze_chunks.py` використовує відносний шлях `Path("../data/processed/chunks.json")`.
   - `data_prep/scripts/test_prompt_builder.py` виконує код на рівні модуля (без `if __name__ == "__main__":`).
   - `data_prep/src/embedder.py` використовує абсолютний імпорт `from src.utils.device import auto_device`, на відміну від відносних імпортів в інших модулях `src/`.
7. **Один неуспішно-форматований файл і один порожній у `data_prep/data/raw/`**
   - У `raw/` є `101+Ways+to+Cope+with+Stress (1).doc` (ігнорується, бо інгестія читає `*.md`) та `9. Understanding Self-Image & Your Multiple Minds.md` (0 байт -> 0 чанків).
