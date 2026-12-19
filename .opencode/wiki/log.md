# Журнал вики

## [2026-12-19] ingest | Инициализация вики курса

- Определено железо: AMD Radeon RX 580 2048SP (4 ГБ VRAM, Polaris/gfx803), AMD FX-4300, 12 ГБ RAM, Windows.
- Зафиксировано ключевое решение: инференс через **llama.cpp + Vulkan** (`llama-server`),
  модель **Qwen2.5-3B-Instruct Q4_K_M** (~1.9 ГБ).
- Причина: ROCm не поддерживает gfx803; PyTorch под AMD на Windows GPU-ускорения не даёт.
- Сверены актуальные артефакты: сборка `llama-b13368-bin-win-vulkan-x64.zip` (release b13368),
  GGUF-файл `qwen2.5-3b-instruct-q4_k_m.gguf` из `Qwen/Qwen2.5-3B-Instruct-GGUF`.
- Созданы страницы: [[entities/environment]], [[concepts/local-inference-stack]],
  [[concepts/rag-pipeline]], [[entities/course-structure]].

## [2026-12-19] ingest | Переработка корневого README

- README переписан под локальный стек: убраны OpenAI/OpenRouter/vLLM как обязательные,
  добавлены требования к железу, инструкция по llama.cpp+Vulkan, FAQ по AMD.

## [2026-12-19] ingest | Методичка

- Создан `METODICHKA.md`: словарь терминов, план по модулям, карта внешних курсов
  (Google/Яндекс/HF), чеклист прохождения.
- Следующий шаг: комментарии «зачем» в коде модулей 0–1; нужно решить, оставлять ли
  `transformers`-загрузку или перевести модуль 0 на `llama-server` (ChatOpenAI).

## [2026-12-19] ingest | Модуль 0 переведён на llama-server

- Решение (подтверждено пользователем): LLM-часть через `ChatOpenAI(base_url=:8080)`,
  `transformers`-загрузка вынесена в отдельный аннотированный `under_the_hood.py`.
- `0_basic_rag/rag_assistant.py` переписан с комментариями «зачем»; RAG-часть сохранена.
- Добавлены `start_server.bat`, обновлены `requirements.txt` (+`langchain-openai`) и README модуля.
- Проверено: `import rag_assistant` проходит; `langchain-openai` установлен в `env`.

## [2026-12-19] ingest | Модуль 1 переведён на llama-server

- `1_llm_control/rag_assistant.py` переписан: `transformers` → `ChatOpenAI`, профили из
  `config.yaml` (`qwen3b` на :8080, `qwen15b` на :8081), добавлена нормализация параметров
  (`max_new_tokens` → `max_tokens`), комментарии «зачем».
- `api.py`: кэш ассистентов по профилю, дефолт `qwen3b`, 400 при неизвестном профиле.
- Обновлены `config.yaml`, `requirements.txt`, `start.bat`, `static/index.html` (профили,
  показ токенов), README модуля.
- Проверено: `py_compile` OK, `_normalize_params` OK, профили читаются.

## [2026-12-19] ingest | Модуль 2 (продвинутый RAG)

- Создан полноценный модуль `2_advanced_rag/`: `rag_assistant.py` (гибрид + реранкинг
  cross-encoder), `evaluate.py` (hit rate @k до/после), `document.txt` (база знаний
  вымышленной компании), README, requirements, start.bat.
- Реранкер: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (~470 МБ, CPU).
- Добавлена страница [[concepts/reranking]]; проверено `py_compile` OK.

## [2026-12-19] ingest | Модуль 3 (агенты)

- Создан `3_agents/`: `tools.py` (инструменты: `search_knowledge_base`, `calculator` с
  `safe_eval` через `ast`), `agent.py` (ручной цикл function calling + `max_steps`),
  `document.txt` (база знаний магазина), README, requirements, start.bat.
- Добавлена страница [[concepts/agents-tool-calling]].
- Проверено: `py_compile` OK, `safe_eval` считает и блокирует опасные выражения.

## [2026-12-19] ingest | Модуль 4 (деплой и мониторинг)

- Создан `4_deployment/`: `app.py` (FastAPI: /ask, /health, /metrics, /stats + middleware),
  `monitoring.py` (метрики вручную, формат Prometheus), `rag.py` (компактное RAG-ядро),
  `Dockerfile` + `docker-compose.yml` (опционально), README, requirements, start.bat.
- Docker/Prometheus/Grafana поданы как опция с оговоркой про слабое железо.
- Добавлена страница [[concepts/service-observability]]; проверено `py_compile` OK.

## [2026-12-19] ingest | Модуль 5 (оптимизация)

- Создан `5_optimization/`: `build_dataset.py` (логи модуля 1 → `dataset.jsonl`),
  `lora_finetune.py` (справочный: план LoRA + проверка ресурсов, `--train` с предохранителями),
  README (таблица квантов Qwen2.5-3B, LoRA/QLoRA, A/B).
- Честно зафиксировано: QLoRA без CUDA не работает, LoRA на CPU непрактична.
- Проверено: `build_dataset.py` собрал 7 примеров из логов; `lora_finetune.py` корректно
  отказывается обучать без CUDA.
- Добавлена страница [[concepts/quantization-finetuning]].

## [2026-12-19] ingest | Финальный проект

- Создан `final_project/`: `assistant.py` (агентный RAG по папке `documents/`),
  `app.py` (FastAPI + метрики), `evaluate.py` (hit rate @k), `documents/` (faq/pricing/warranty),
  README, requirements, start.bat.
- Проверено: `py_compile` OK, `safe_eval` считает, документы найдены.

## [2026-12-19] ingest | Скрипты установки и запуска в корне

- Корневой `requirements.txt` заменён с `pip freeze` (UTF-16) на курируемый UTF-8-список.
- Добавлены `install.ps1` (venv + зависимости + движок llama.cpp Vulkan + модель) и
  `start_server.ps1` (запуск llama-server), плюс обёртки `install.bat` / `start_server.bat`.
- `.gitignore`: добавлены `tools/`, `*.gguf`.
- `.ps1` сохранены с UTF-8 BOM (для кириллицы в PowerShell 5.1); синтаксис проверен парсером.
- README: быстрый старт через скрипты (Вариант А) + ручной (Вариант Б).
- Добавлена страница [[entities/install-scripts]].

## [2026-12-19] ingest | Единый requirements.txt

- Зависимости всех модулей объединены в **один** корневой `requirements.txt` (добавлены
  `python-dotenv`, `accelerate`). Модульные `requirements.txt` стали указателями на корневой.
- Команды установки в README модулей обновлены: `pip install -r ..\requirements.txt`.
- Установка теперь выполняется один раз (скриптом `install.ps1` или из корня).

## [2026-12-19] lint | Проверка вики

- 11 страниц (9 контентных). Dangling/orphans/dead sourceRefs — **0**, индекс покрывает всё.
- «Stale» (8 страниц) — это ожидаемо: все правки сделаны сегодня и ещё не закоммичены
  (working-tree dirty новее lastReviewed). Не является проблемой контента.
- Judgment-проверки: противоречий не найдено; все ключевые концепции имеют свои страницы.
