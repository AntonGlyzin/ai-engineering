---
title: Локальный стек инференса (llama.cpp + Vulkan)
tags: [concept, inference, llama.cpp, vulkan, amd]
sourceRefs: [README.md, METODICHKA.md, 0_basic_rag/rag_assistant.py]
lastReviewed: 2026-12-19
---

# Локальный стек инференса

Ключевое архитектурное решение курса: **LLM считает llama.cpp с бэкендом Vulkan**, а не
Python-код напрямую.

## Путь запроса

```
GGUF-файл модели (Q4_K_M)
      │  загружает
      ▼
llama-server.exe  ──(Vulkan)──►  GPU AMD RX 580
      │  отдаёт OpenAI-совместимый HTTP API
      ▼  http://127.0.0.1:8080/v1
Python / LangChain (ChatOpenAI base_url=...)
```

## Почему так

- **Vulkan** — кросс-вендорный графический API. llama.cpp умеет считать на GPU через него
  без ROCm, поэтому работает даже на старой Polaris (`gfx803`), для которой ROCm закрыт
  (см. [[entities/environment]]).
- **GGUF + квантование** — формат и способ сжатия весов (Q4_K_M ≈ 4 бита на вес). Модель
  сжимается с ~6 ГБ (fp16) до ~1.9 ГБ и влезает в 4 ГБ VRAM.
- **llama-server** отдаёт API, совместимый с OpenAI (`/v1/chat/completions`). Благодаря этому
  код на LangChain не зависит от того, где живёт модель: облако или свой ПК. Это и есть
  образовательный трюк — «переключатель» между локальным и облачным миром.
- **`-ngl N`** (n-gpu-layers) — сколько слоёв модели выгрузить на GPU. `-ngl 99` = все слои
  на видеокарту. Если VRAM не хватает — уменьшаем, остальное считает CPU.

## Что остаётся на CPU

Модель эмбеддингов (`multilingual-e5-small`) маленькая и считается на CPU — это нормально и
не является узким местом RAG. См. [[concepts/rag-pipeline]].

## Связанные заметки

- [[entities/environment]] — почему не PyTorch/ROCm.
- [[entities/course-structure]] — где этот стек применяется в модулях.
