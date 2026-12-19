# 🚀 Локальный AI-инженер: LLM на своём ПК

> Практический курс: от «что такое LLM» до собственного RAG-ассистента, работающего
> **локально, на твоей видеокарте**. Без облака, без API-ключей, без оплаты за токены.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![llama.cpp](https://img.shields.io/badge/llama.cpp-Vulkan-green)](https://github.com/ggml-org/llama.cpp)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

## 📖 О курсе

Этот репозиторий — учебный проект: каждый модуль показывает, как устроены современные
ИИ-системы, но **всё считается на твоём компьютере**. Никаких удалённых серверов и
подписок — модель живёт у тебя на диске, а вычисления идут через твою видеокарту.

**Что ты освоишь:**

- 🧩 Как устроен инференс LLM: токены, эмбеддинги, квантование, KV-кэш.
- 🎛️ Как запускать модель локально и управлять её поведением (температура, контекст).
- 🔍 RAG — как заставить модель отвечать по **твоим** документам.
- 🤖 Агенты — как дать модели инструменты (поиск, вызовы функций).
- 🚀 Как завернуть это в сервис с API и мониторингом.

> **Почему локально?** Это лучший способ *понять*, как работает LLM: всё видно, всё под
> контролем, и ничего не скрыто за API. Плюс — данные не покидают твою машину.

---

## 💻 Твоё железо и что оно умеет

Курс рассчитан на **скромную** машину. Референсная конфигурация этого репозитория:

| Компонент | Значение |
| --- | --- |
| Видеокарта | **AMD Radeon RX 580 2048SP, 4 ГБ VRAM** (архитектура Polaris) |
| Процессор | AMD FX-4300 (4 ядра) |
| ОЗУ | 12 ГБ |
| ОС | Windows |

На этом железе комфортно идёт модель **Qwen2.5-3B-Instruct** в кванте **Q4_K_M** (~1.9 ГБ).

> Если у тебя другая карта (NVIDIA, более новая AMD, Apple Silicon) — всё описанное тоже
> работает, просто будет быстрее. Достаточно подставить подходящую сборку llama.cpp.

---

## 🧠 Ключевое решение: llama.cpp + Vulkan

Обычный учебный код на Python (`transformers` + `torch`) на этой машине **не использует
видеокарту**:

- **ROCm** (AMD-аналог CUDA) не поддерживает старую архитектуру `gfx803` (это как раз RX 580).
- **PyTorch под Windows** не даёт ускорения на AMD-видеокартах.

Поэтому мы считаем модель движком **llama.cpp с бэкендом Vulkan**. Vulkan — кросс-вендорный
графический API, он работает даже на этой карте. Схема такая:

```
GGUF-модель ──► llama-server.exe ──(Vulkan)──► GPU
                      │
                      └──► HTTP API на http://127.0.0.1:8080/v1
                                   ▲
                            Python / LangChain
```

`llama-server` отдаёт **OpenAI-совместимый API**. Для Python-кода это означает: модель «живёт»
за обычным HTTP-эндпоинтом, и наш код не зависит от того, локальная она или облачная.

---

## 🗺️ Структура репозитория

```
ai-engineering/
├── 0_basic_rag/       # 🔰 Базовый RAG: чанки, эмбеддинги, FAISS
├── 1_llm_control/     # 🎛️ Управление LLM: параметры, логирование, API
├── 2_advanced_rag/    # 📚 Продвинутый RAG: гибридный поиск, реранкинг
├── 3_agents/          # 🤖 Агенты: function calling
├── 4_deployment/      # 🚀 Деплой и мониторинг
├── 5_optimization/    # ⚡ Оптимизация и fine-tuning
├── final_project/     # 🏆 Итоговый проект
├── models/            # 📦 Скачанные GGUF-модели (в .gitignore)
├── tools/llama.cpp/   # 🛠️ Бинарники llama.cpp (в .gitignore)
├── METODICHKA.md      # 📘 Методичка: план обучения и теория
└── requirements.txt   # Общие зависимости Python
```

---

## 🚀 Быстрый старт

### Вариант А: один скрипт (рекомендуется)

Скрипт сам создаст окружение, поставит зависимости, скачает движок llama.cpp (Vulkan)
и модель, а второй скрипт запустит сервер.

```powershell
# из корня репозитория
.\install.ps1        # venv + зависимости + движок llama.cpp + модель (~2 ГБ)
.\start_server.ps1   # запуск локальной модели (держи окно открытым)
```

**Важно:** зависимости ставятся в `env`, а не в системный Python. В новом окне
терминала (там, где будешь запускать модули) активируй окружение:

```powershell
. .\env\Scripts\Activate.ps1     # в приглашении появится (env)
```

После этого `python` будет указывать на Python курса. Если активация скриптов
запрещена, можно не активировать окружение, а вызывать Python напрямую:
`.\env\Scripts\python.exe 0_basic_rag\rag_assistant.py`.

Если PowerShell блокирует запуск скриптов — разреши их для текущего сеанса:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Или просто дважды кликни `install.bat`, а затем `start_server.bat`.

> Полезные флаги: `.\install.ps1 -SkipModel` (без модели), `.\start_server.ps1 -GpuLayers 20`
> (если не хватает VRAM).

### Вариант Б: вручную (чтобы понять каждый шаг)

### Шаг 0. Виртуальное окружение Python

```powershell
# из корня репозитория
python -m venv env
.\env\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Шаг 1. Скачать движок llama.cpp (сборка Vulkan)

1. Открой страницу релизов: <https://github.com/ggml-org/llama.cpp/releases>
2. Скачай последний файл с именем вида **`llama-*-bin-win-vulkan-x64.zip`**
   (на момент написания — `llama-b13368-bin-win-vulkan-x64.zip`).
3. Распакуй архив в `tools/llama.cpp/` так, чтобы получилось:
   `tools/llama.cpp/llama-server.exe`

### Шаг 2. Скачать модель

```powershell
# Вариант A: через Hugging Face CLI
hf download Qwen/Qwen2.5-3B-Instruct-GGUF qwen2.5-3b-instruct-q4_k_m.gguf --local-dir models

# Вариант B: вручную
# https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
```

### Шаг 3. Запустить локальный сервер модели

```powershell
.\tools\llama.cpp\llama-server.exe `
  -m .\models\qwen2.5-3b-instruct-q4_k_m.gguf `
  -ngl 99 `        # выгрузить все слои на GPU (Vulkan)
  -c 4096 `        # размер контекста
  --host 127.0.0.1 --port 8080
```

После старта открой <http://127.0.0.1:8080> — там встроенный веб-чат. Это самый простой
способ убедиться, что модель работает **на видеокарте** (в логе загрузки будет указан
`Vulkan0` и число выгруженных слоёв).

> Если при старте не хватает VRAM — уменьши `-ngl` (например, `-ngl 20`): часть слоёв
> останется на CPU, ответы станут медленнее, но заработают.

### Шаг 4. Первый модуль

```powershell
cd 0_basic_rag
..\env\Scripts\python.exe rag_assistant.py
```

> Первый запуск займёт чуть больше времени: дополнительно скачается компактная
> модель эмбеддингов (~470 МБ). Модуль 2 скачает ещё реранкер (~470 МБ).
> В конце должны напечататься ответ и 4 источника. Если видишь
> `ModuleNotFoundError` — значит, запущен не Python из `env` (см. выше).

---

## 📚 Модули курса

| # | Модуль | О чём | Ссылка |
| --- | --- | --- | --- |
| 0 | Базовый RAG | чанкинг, эмбеддинги, FAISS, генерация по документу | [→](0_basic_rag/README.md) |
| 1 | Управление LLM | параметры генерации, логирование, HTTP API | [→](1_llm_control/README.md) |
| 2 | Продвинутый RAG | гибридный поиск (BM25 + вектор), реранкинг, оценка | [→](2_advanced_rag/README.md) |
| 3 | Агенты | function calling, ReAct | [→](3_agents/README.md) |
| 4 | Деплой и мониторинг | FastAPI, Docker, метрики | [→](4_deployment/README.md) |
| 5 | Оптимизация | квантование, LoRA/QLoRA, A/B | [→](5_optimization/README.md) |
| 🏆 | Итоговый проект | RAG + агент + сервис | [→](final_project/README.md) |

Подробный план, теория и ссылки на внешние курсы (Google, Яндекс) — в
**[METODICHKA.md](METODICHKA.md)**.

---

## ✅ Требования

- **Железо:** видеокарта с поддержкой Vulkan (подойдёт почти любая, включая RX 580),
  ≥ 8 ГБ ОЗУ. По диску: окружение `env` ~1,3 ГБ, движок + модель ~2,2 ГБ,
  эмбеддинги ~470 МБ, реранкер (модуль 2) ~470 МБ — закладывай **~5–6 ГБ**.
- **ПО:** Python 3.10+, Windows 10/11 (Linux тоже работает — бери сборку под свою ОС).
- **Знания:** базовый Python. Опыт с ML не нужен — всё объясняем с нуля.

---

## 🆘 Частые проблемы

| Симптом | Причина / решение |
| --- | --- |
| Модель считает **очень медленно**, в логе `CPU` | Не выгрузились слои на GPU. Проверь, что скачана сборка **vulkan**, и что стоит `-ngl 99`. |
| `error: could not load model` | Неверный путь к `.gguf` или файл не докачался. |
| `failed to allocate` / падение при старте | Не хватает VRAM. Уменьши `-ngl` или `-c` (контекст). |
| `torch` не видит GPU | Так и должно быть на AMD/Windows. Мы и не используем `torch` для LLM — считает llama.cpp. |
| Порт 8080 занят | Смени `--port 8081` и передай тот же адрес в Python. |
| `ModuleNotFoundError` (`langchain`, `faiss`, `fastapi`…) | Не активировано окружение или запущен системный Python. Активируй `. .\env\Scripts\Activate.ps1` или запускай через `.\\env\\Scripts\\python.exe`. |

---

## 🔗 Полезные ресурсы

- **llama.cpp** — <https://github.com/ggml-org/llama.cpp>
- **Qwen2.5** — <https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF>
- **Внешние курсы для новичка** (см. подробнее в методичке):
  - Google — [Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course),
    [Introduction to Generative AI](https://www.cloudskillsboost.google/course_templates/536).
  - Яндекс — [Основы промпт-инжиниринга](https://practicum.yandex.ru/prompt-engineering/),
    курсы [Yandex Cloud](https://yandex.cloud/ru/training).
  - Hugging Face — [LLM Course](https://huggingface.co/learn/llm-course).

---

## 📄 Лицензия

MIT — используй, изменяй и учись свободно.
