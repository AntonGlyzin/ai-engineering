---
title: Окружение (железо и рантайм)
tags: [entity, hardware, amd, windows]
sourceRefs: [README.md, METODICHKA.md]
lastReviewed: 2026-12-19
---

# Окружение

Проверено на этой машине (2026-12-19, через `Get-CimInstance`).

## Железо

| Компонент | Значение | Комментарий |
| --- | --- | --- |
| GPU | AMD Radeon RX 580 2048SP, 4 ГБ VRAM | Архитектура Polaris, `gfx803` |
| CPU | AMD FX-4300 (4 ядра, 2012 г.) | Есть AVX, **нет AVX2** — слабый для CPU-инференса |
| RAM | 12 ГБ | Достаточно для 3B-модели в Q4 |
| ОС | Windows (win32) | PyTorch/ROCm под AMD здесь не работают |

## Что это значит для выбора рантайма

- **ROCm не поддерживает `gfx803`** — карта отброшена из списка поддерживаемых ещё в ранних
  версиях. Значит, путь «Ollama/ROCm» или «PyTorch+HIP» для неё закрыт.
- **PyTorch под Windows не даёт AMD-ускорения**: официальных GPU-колёс для AMD на Windows нет.
  Код на `transformers` + `torch` с `device_map="cpu"` считает на CPU.
- Рабочий GPU-путь для этой карты — **Vulkan через llama.cpp** (см. [[concepts/local-inference-stack]]).

## Проверенные артефакты (2026-12-19)

- Сборка llama.cpp: `llama-b13368-bin-win-vulkan-x64.zip`
  (release `b13368`, репозиторий `ggml-org/llama.cpp`).
- Модель: `qwen2.5-3b-instruct-q4_k_m.gguf` из `Qwen/Qwen2.5-3B-Instruct-GGUF` (~1.9 ГБ).
- Эмбеддинги: `intfloat/multilingual-e5-small` (или `sergeyzh/LaBSE-ru-turbo`), считаются на CPU.

## Ограничения 4 ГБ VRAM

Q4_K_M для 3B ≈ 1.9 ГБ весов. Остаток уходит на KV-кэш контекста. Практический предел:
контекст `-c 4096` (при больших значениях возможен выход за VRAM → часть слоёв придётся
оставить на CPU через `-ngl`).
