---
title: AI-Engineering — Wiki
tags: [index, overview]
sourceRefs: [README.md, METODICHKA.md]
lastReviewed: 2026-12-19
---

# Wiki: курс «Локальные LLM на своём ПК»

Учебный проект: запуск и использование больших языковых моделей **локально, на своей
видеокарте**, без облака и API-ключей. Цель — дать новичку целостную картину: от «что такое
токен и эмбеддинг» до собственного RAG-ассистента, отвечающего по документам.

## Страницы

### Концепции
- [[concepts/local-inference-stack]] — почему для этой машины выбран llama.cpp + Vulkan, а не
  PyTorch/ROCm; как устроен путь «модель → сервер → Python».
- [[concepts/rag-pipeline]] — из чего состоит RAG: загрузка → чанки → эмбеддинги → поиск →
  генерация, и зачем каждый шаг.
- [[concepts/reranking]] — двухэтапный поиск: быстрые кандидаты → точный cross-encoder.
- [[concepts/agents-tool-calling]] — агент с инструментами: цикл «думал → сделал → посмотрел».
- [[concepts/service-observability]] — health-чеки и метрики сервиса.
- [[concepts/quantization-finetuning]] — квантование (размеры Qwen2.5-3B) и LoRA/QLoRA.

### Сущности
- [[entities/environment]] — проверенное железо и факты об окружении (RX 580, FX-4300, 12 ГБ).
- [[entities/course-structure]] — модули 0–5 и итоговый проект.
- [[entities/install-scripts]] — install.ps1 / start_server.ps1: установка движка и модели.

### Служебное
- [[log]] — хронология работы над вики.
