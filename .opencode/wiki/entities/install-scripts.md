---
title: Скрипты установки и запуска (install.ps1 / start_server.ps1)
tags: [entity, scripts, setup, environment]
sourceRefs: [install.ps1, start_server.ps1, install.bat, start_server.bat, requirements.txt]
lastReviewed: 2026-12-19
---

# Скрипты установки и запуска

В корне репозитория — автоматизация локального стека. Идемпотентны: можно запускать повторно.

## install.ps1

1. Создаёт venv `env/`.
2. Ставит зависимости из `requirements.txt`.
3. Скачивает движок **llama.cpp** (сборка `*bin-win-vulkan-x64.zip`) через GitHub API
   последнего релиза → распаковывает в `tools/llama.cpp/`.
4. Скачивает модель **Qwen2.5-3B-Instruct Q4_K_M** через `curl.exe` в `models/`.

Флаги: `-SkipModel`, `-SkipEngine`, `-ModelFile ...`, `-ModelRepo ...`.
Обёртка для двойного клика: `install.bat`.

## start_server.ps1

Запускает `llama-server.exe` с моделью на GPU: `-ngl 99 -c 4096 --port 8080`.
Флаги: `-GpuLayers` (слои на GPU), `-Context`, `-Port`, `-Model`.
Обёртка: `start_server.bat`.

## Важные детали

- `requirements.txt` в корне — **курируемый** список стека (раньше был `pip freeze` в UTF-16).
- Зависимости **едины**: файлы `requirements.txt` в модулях — лишь указатели на корневой.
  Установка выполняется один раз (скриптом или `pip install -r requirements.txt` из корня).
- `.gitignore` игнорирует `tools/`, `models/`, `*.gguf`, `env/`.
- `.ps1`-файлы сохранены с **UTF-8 BOM**, чтобы Windows PowerShell 5.1 корректно читал
  кириллицу в сообщениях.

## Связанные заметки

- [[concepts/local-inference-stack]] — что именно ставит скрипт и почему Vulkan.
- [[entities/environment]] — характеристики машины.
