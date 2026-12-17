# Статус проєкту

Останнє оновлення: за аналізом коду на коміті `db3672e` та фіксацією рішень власника проєкту.

---

## Поточний фокус

Зараз активні кодові задачі поставлено на паузу. Документацію, `.gitignore` та залежності узгоджено з прийнятими рішеннями; реалізацію нових фіч, міграцію на Qdrant, зовнішні LLM та перенесення точки входу в корінь відкладено.

## Прийняті рішення

1. **Точка входу**: робочі скрипти залишаються в `data_prep/` (`scripts/run_bot.py`, `scripts/run_ingestion.py`); перенесення в корінь (`main.py`) — пізніше.
2. **Політика без релевантного контексту**: дозволяти загальні знання LLM із явною позначкою для користувача, що інформація не з матеріалів курсу *(поки не реалізовано в коді)*.
3. **Цільове середовище**: бот запускається на **macOS**, **Python `3.14.7`**.
4. **Базові правки інфраструктури**: виправлено `.gitignore` (покрито `data_prep/data/`) та додано `python-dotenv` у `requirements.txt` і `data_prep/requirements.txt`.
5. **Подальші задачі**: поки на паузі.

---

## 1. Що готово

- **Офлайн-пайплайн підготовки даних (`data_prep/`)**:
  - `src/loader.py` — завантаження й потокове читання `.md` файлів (`iter_markdown_files`, `load_markdown_files`), екстракція `lesson_id` та `lesson_title` з імені файлу.
  - `src/cleaner.py` — видалення таймкодів, тегів шуму та нормалізація переносів рядків субтитрів.
  - `src/chunker.py` — реченнєво-безпечний чанкінг з overlap, `topic_shift` маркерами (EN/RU/UK) і захистом від зациклення на довгих реченнях.
  - `src/embedder.py` — обгортка над `SentenceTransformer` (`intfloat/multilingual-e5-large`) з `fp16` на GPU/MPS, батчевим стрімінгом, L2-нормалізацією та окремими методами `embed_passages` / `embed_query`.
  - `src/storage.py` — batch та інкрементальне збереження (`ChunkJsonWriter`, `FaissIndexBuilder` поверх `faiss.IndexFlatIP`).
  - `scripts/run_ingestion.py` та `scripts/analyze_chunks.py` — повний потоковий запуск інгестії з таймінгами й пропуском помилкових уроків, а також аналітика чанків.
- **Шар пошуку (`data_prep/src/retrieval/`)**:
  - `Retriever` завантажує `index.faiss` і `chunks.json`, перевіряє їхню консистентність (`ntotal == len(chunks)`) і повертає `list[RetrievedChunk]`.
- **Шар побудови промпта (`data_prep/src/prompt/`)**:
  - `PromptBuilder`, `BuiltPrompt` і шаблони в `templates.py` з контролем бюджету (`MAX_CONTEXT_TOKENS = 3000`, tail-drop усічення, top-1 чанк включається завжди).
- **LLM-шар (`data_prep/src/llm/`)**:
  - Інтерфейс `BaseLLM`, контракт `Answer`, фабрика `get_llm()`, локальний бекенд `LocalHFModel` (`Qwen/Qwen3-8B`), квантизація `BitsAndBytesConfig` (`4bit`/`8bit`/`none`), автовибір `flash_attention_2` на CUDA і спільний `auto_device()`.
- **RAG-оркестрація та дебаг**:
  - `RAGPipeline` і `build_default_pipeline()` у `src/rag/pipeline.py`, точка композиції `src/app.py:build_application()`.
  - Централізований дебаг по етапах у `src/debug.py` (без витоку повних повідомлень у логах бота).
- **Telegram-бот (`data_prep/src/bot/telegram_bot.py`, `data_prep/scripts/run_bot.py`)**:
  - Команди `/start`, `/help`, обробка текстових питань через `asyncio.to_thread(self.pipeline.answer, text)`, періодичний `ChatAction.TYPING`, обробка помилок із відповіддю `GENERIC_ERROR_MESSAGE`.
- **Ручні smoke-скрипти**: `test_retrieval.py`, `test_prompt_builder.py`, `test_llm.py`, `test_pipeline.py`.
- **Базова гігієна репозиторію**: `.gitignore` тепер ігнорує `data/raw/`, `data/processed/`, `data/enrichment/` та `data_prep/data/{raw,processed,enrichment}/`; `python-dotenv` додано в обидва `requirements.txt`.

---

## 2. Що не готово / відкладено

- **Fallback на загальні знання з позначкою**: промпти в `templates.py` досі суворо забороняють зовнішні знання, а `Retriever.search()` не має порогу схожості (`similarity threshold`) для детекції нерелевантного контексту.
- **Адаптація під цільове середовище (Mac, Python 3.14.7)**: локальний `.venv` (Python 3.14.7) поки містить лише `pip`, а `data_prep/config.py` налаштований під `HF_LLM_QUANTIZATION = "4bit"` (`bitsandbytes` для 12 ГБ CUDA GPU), що потребуватиме адаптації під MPS/CPU на macOS.
- **Перенесення точки входу в корінь (`main.py`)**: відкладено; зараз `main.py` порожній, а запуск іде з `data_prep/scripts/run_bot.py`.
- **Автоматизовані тести та CI**: немає `pytest`/`unittest` із моками/фейками (хоча DI у конструкторах уже підготовлено під них).
- **Production векторна БД (Qdrant)**: згадується в `.env.example` (`QDRANT_URL`), `.gitignore` (`qdrant_storage/`) і `storage.py`, але відкладено — працює лише локальний FAISS.
- **Віддалені / альтернативні LLM-провайдери**: OpenAI / Groq / Ollama згадані в коментарях `client.py`, `factory.py`, `.env.example`, але реалізовано лише `"huggingface"`.
- **Пам'ять діалогу (multi-turn)**: у `prompt/builder.py` явно зазначено, що підтримується лише single-turn.
- **Інші фронтенди**: `src/app.py` закладає точку інтеграції для CLI / FastAPI / Discord, але реалізовано лише Telegram-бот.
- **Стрімінг генерації LLM**: у `huggingface_llm.py` згадано як майбутнє розширення (`TextIteratorStreamer`), наразі генерація синхронна.
- **Цитування уроків у відповіді користувачу**: `Answer.chunks_used` повертається з пайплайну, але `TelegramBot` відправляє лише `answer.text`.
- **Точний підрахунок токенів**: у `chunker.py`, `builder.py` і `debug.py` токени рахуються наближено через `len(text.split())`, без реального токенізатора.
- **Дані курсу**: директорія `data_prep/data/` у репозиторії відсутня (очікувано для комерційного курсу).

---

## 3. Відомі проблеми та розбіжності в коді

1. **Не реалізовано цільову поведінку без контексту та поріг схожості**
   - `Retriever.search()` завжди повертає до `top_k` чанків незалежно від `similarity`.
   - `SYSTEM_PROMPT_TEMPLATE` і `NO_CONTEXT_NOTICE` у `data_prep/src/prompt/templates.py` все ще суворо забороняють зовнішні знання замість узгодженої відповіді із загальних знань із позначкою.
2. **CUDA-орієнтований дефолт `config.py` vs запуск на macOS + Python 3.14.7**
   - У `data_prep/config.py` задано `HF_LLM_QUANTIZATION = "4bit"` (`bitsandbytes` NF4, розраховано під 12 ГБ VRAM RTX 4070), що на macOS (`mps`/`cpu`) потребуватиме вимкнення `bitsandbytes` або вибору іншої моделі/формату; також варто перевірити сумісність коліс `torch`/`faiss-cpu`/`bitsandbytes` під Python 3.14.7 при встановленні `.venv`.
3. **Залежності в `requirements.txt`**
   - `transformers` імпортується напряму (`huggingface_llm.py`, `quantization.py`), але не вказаний явно в `requirements.txt` (тягнеться транзитивно через `sentence-transformers`).
   - `python-telegram-bot` і `python-dotenv` вказані без версій; кореневий `requirements.txt` дублює `data_prep/requirements.txt`.
4. **Конкурентний доступ до локальної LLM у `TelegramBot`**
   - `_handle_message()` викликає `asyncio.to_thread(self.pipeline.answer, text)` без черги чи `asyncio.Lock` / `Semaphore`. При одночасних запитах можливі паралельні виклики PyTorch `model.generate()` на одному пристрої (ризик OOM або проблем потокобезпечності).
5. **Немає розбиття довгих відповідей під ліміт Telegram**
   - `TelegramBot._handle_message()` передає `answer.text` одним викликом `message.reply_text()` без поділу за лімітом Telegram (4096 символів); наразі це частково обмежується через `HF_LLM_MAX_NEW_TOKENS = 512`.
6. **Розсинхронізація `.env.example` і `data_prep/config.py`**
   - `.env.example` містить `OPENAI_API_KEY`, `QDRANT_URL`, `LLM_PROVIDER`, але `data_prep/config.py` читає з оточення лише `TELEGRAM_BOT_TOKEN`; `LLM_PROVIDER = "huggingface"` і всі `DEBUG* = True` захардкоджені в `config.py`.
7. **Крихкі місця у скриптах та імпортах**
   - `data_prep/scripts/analyze_chunks.py` використовує відносний шлях `Path("../data/processed/chunks.json")`, тому падає при запуску не з `data_prep/scripts/`.
   - `data_prep/scripts/test_prompt_builder.py` виконує ініціалізацію моделей та індексу на рівні модуля (без `if __name__ == "__main__":`).
   - `data_prep/src/embedder.py` використовує абсолютний імпорт `from src.utils.device import auto_device`, тоді як решта модулів у `src/` використовують відносні імпорти.
