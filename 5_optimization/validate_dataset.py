"""
Модуль 5. Механическая проверка датасета (без LLM).

Ловит то, что можно проверить кодом: битые строки JSON, пустые поля,
дубли вопросов, слишком длинные ответы. Смысловые ошибки (выдуманные факты,
неверные имена) так не поймать — их нужно сверять с документом глазами.

Запуск:
  ..\\env\\Scripts\\python.exe validate_dataset.py dataset.jsonl
  ..\\env\\Scripts\\python.exe validate_dataset.py dataset_bad_examples.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def load_rows(path):
    rows, errors = [], []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"строка {lineno}: битый JSON ({e})")
                continue
            if not isinstance(rec, dict):
                errors.append(f"строка {lineno}: ожидался объект JSON")
                continue
            for key in ("instruction", "response"):
                if not isinstance(rec.get(key), str) or not rec[key].strip():
                    errors.append(f"строка {lineno}: пустое или не строковое поле '{key}'")
            if isinstance(rec.get("response"), str) and len(rec["response"]) > 1500:
                errors.append(f"строка {lineno}: слишком длинный ответ ({len(rec['response'])} символов)")
            rows.append(rec)
    return rows, errors


def main():
    ap = argparse.ArgumentParser(description="Проверка датасета для обучения")
    ap.add_argument(
        "path",
        nargs="?",
        default=str(Path(__file__).with_name("dataset.jsonl")),
        help="путь к JSONL-файлу (по умолчанию dataset.jsonl)",
    )
    args = ap.parse_args()
    path = Path(args.path)
    if not path.exists():
        print(f"Файл не найден: {path}")
        sys.exit(2)

    rows, errors = load_rows(path)
    instructions = [r.get("instruction", "").strip().lower() for r in rows if isinstance(r.get("instruction"), str)]
    counts = Counter(instructions)
    duplicates = sum(n - 1 for n in counts.values() if n > 1)

    print(f"Файл: {path}")
    print(f"Записей: {len(rows)}; уникальных вопросов: {len(counts)}; лишних дублей: {duplicates}")
    if duplicates:
        for q, n in counts.items():
            if n > 1:
                print(f"  ДУБЛЬ x{n}: {q[:90]}")
        errors.append(
            f"дубли вопросов: {duplicates} лишних строк (уникальных {len(counts)} из {len(rows)})"
        )

    if errors:
        print(f"\nПроблемы ({len(errors)}):")
        for e in errors[:30]:
            print("  -", e)
        if len(errors) > 30:
            print(f"  ... ещё {len(errors) - 30}")
        print("\nДатасет НЕ прошёл механическую проверку.")
        sys.exit(1)

    print("\nМеханическая проверка ОК (JSON, поля, дубли, длина).")
    print("Осталось главное: сверить факты в ответах с документом глазами.")
    print("Подсказка: плохие примеры — в dataset_bad_examples.jsonl.")


if __name__ == "__main__":
    main()
