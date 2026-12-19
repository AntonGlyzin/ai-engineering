"""
Модуль 5. Дообучение LoRA — СПРАВОЧНЫЙ скрипт с честной проверкой ресурсов.

ЧТО ТАКОЕ LoRA (Low-Rank Adaptation)
------------------------------------
Вместо переобучения ВСЕХ весов модели мы обучаем маленькие «добавки» — адаптеры.
Обучаемых параметров в 100–1000 раз меньше, поэтому и памяти нужно намного меньше.
QLoRA — то же самое, но базовые веса ещё и сжаты в 4 бита (требует CUDA/bitsandbytes).

ЧЕСТНО ПРО НАШЕ ЖЕЛЕЗО (RX 580, 4 ГБ VRAM)
------------------------------------------
  - QLoRA требует bitsandbytes + CUDA → на нашей AMD НЕ работает.
  - LoRA на CPU технически возможна, но обучение даже модели 0.5B займёт часы-сутки.
Поэтому по умолчанию скрипт НЕ обучает, а показывает план и проверяет ресурсы.
Реальное обучение включается флагом --train (и только если ресурсы позволяют).

Запуск:
  python lora_finetune.py            # показать план и проверить окружение
  python lora_finetune.py --train    # попытаться запустить обучение
"""

import argparse
import json
from pathlib import Path

BASE = Path(__file__).parent
DATASET = BASE / "dataset.jsonl"

PLAN = """\
ПЛАН ДООБУЧЕНИЯ LoRA (на подходящем железе):

  1. Данные.      dataset.jsonl из build_dataset.py (пары instruction/response).
  2. База.        небольшая instruct-модель, например Qwen2.5-0.5B-Instruct.
  3. LoRA.        обучаем только адаптеры (r=8..16), базовые веса заморожены.
  4. Обучение.    peft + transformers + trl (SFTTrainer).
  5. Проверка.    сравнить ответы ДО и ПОСЛЕ на отложенных вопросах (A/B).

Минимальные ресурсы для LoRA (не QLoRA) на 0.5B: ~8 ГБ VRAM (или терпеливый CPU).
Для QLoRA: CUDA-видеокарта с поддержкой bitsandbytes.
"""


def report_environment():
    """Показать, что есть из инструментов и хватает ли ресурсов."""
    print("Проверка окружения:")

    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"  torch: {torch.__version__} | CUDA доступна: {cuda}")
        if cuda:
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / 1e9
            print(f"  GPU: {props.name} | VRAM: {vram_gb:.1f} ГБ")
            return {"torch": True, "cuda": True, "vram_gb": vram_gb}
        return {"torch": True, "cuda": False, "vram_gb": 0.0}
    except ImportError:
        print("  torch не установлен (pip install torch)")
        return {"torch": False, "cuda": False, "vram_gb": 0.0}


def dataset_stats():
    if not DATASET.exists():
        print(f"\nДатасет не найден: {DATASET}")
        print("Сначала выполни: python build_dataset.py")
        return 0
    with open(DATASET, encoding="utf-8") as f:
        n = sum(1 for line in f if line.strip())
    print(f"\nДатасет: {DATASET} — примеров: {n}")
    return n


def try_train(env, n_examples):
    """Попытка реального обучения — с явными предохранителями."""
    if not env.get("cuda"):
        print("\n[ОТКАЗ] Нет CUDA-видеокарты. Обучение LoRA/QLoRA на этом железе")
        print("        практически невыполнимо: CPU-обучение займёт часы-сутки.")
        print("        Запусти этот шаг на машине с NVIDIA GPU или в облаке.")
        return
    if n_examples < 10:
        print("\n[ОТКАЗ] Слишком мало примеров (< 10). Собери больше данных.")
        return

    try:
        import peft  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        print("\n[ОТКАЗ] Нужны peft и transformers:")
        print("        pip install peft datasets trl")
        return

    print("\nРесурсы позволяют. НО: этот учебный скрипт — только план и проверка.")
    print("Реального обучения здесь нет: SFTTrainer не запускается даже при CUDA.")
    print("Реализация обучения выходит за рамки курса — но все шаги плана выше.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="реально запустить обучение")
    args = ap.parse_args()

    print(PLAN)
    env = report_environment()
    n = dataset_stats()

    if args.train:
        try_train(env, n)
    else:
        print("\nЭто был сухой прогон. Реальное обучение: python lora_finetune.py --train")
        print("(и только если окружение позволяет — см. вывод выше).")


if __name__ == "__main__":
    main()
