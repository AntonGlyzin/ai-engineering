"""
Модуль 5. Сборка датасета для дообучения из логов запросов.

ЗАЧЕМ ЭТОТ ШАГ:
  Хороший датасет — 90% успеха дообучения. Логи (модуль 1) — бесплатный источник
  реальных вопросов и ответов. Здесь мы превращаем их в формат для fine-tuning.

ФОРМАТ (instruction tuning): одна строка JSON на пример
  {"instruction": "<вопрос>", "response": "<ответ>"}

ВАЖНО:
  - Результат пишется в dataset.generated.jsonl и НЕ перезаписывает чистый
    пример dataset.jsonl.
  - Ответы из логов — черновик: маленькая модель могла ошибиться или
    повториться. После сборки проверь файл глазами и запусти
    validate_dataset.py.

Запуск:
  python build_dataset.py
  python validate_dataset.py dataset.generated.jsonl
"""

import json
import shutil
from pathlib import Path

BASE = Path(__file__).parent
# Логи модуля 1 — реальные запросы пользователей.
LOG_FILE = BASE.parent / "1_llm_control" / "logs" / "requests.log"
# Чистый пример, который проверен по документу (не перезаписывается).
CLEAN_EXAMPLE = BASE / "dataset.jsonl"
# Результат сборки из логов.
OUT = BASE / "dataset.generated.jsonl"


def load_from_logs():
    """Прочитать лог модуля 1 и вытащить пары вопрос/ответ. None, если лога нет."""
    if not LOG_FILE.exists():
        return None

    rows = []
    with open(LOG_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # битую строку просто пропускаем
            q, a = rec.get("query"), rec.get("answer")
            if q and a:
                rows.append({"instruction": q.strip(), "response": a.strip()})
    return rows


def dedupe(rows):
    """Убрать повторы по вопросу (без учёта регистра и пробелов по краям)."""
    seen = set()
    unique = []
    for row in rows:
        key = row["instruction"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def main():
    rows = load_from_logs()
    if rows is None:
        print(f"Лог не найден: {LOG_FILE}")
        print("Сначала поработай с модулем 1, чтобы накопить запросы.")
        print("Пока записываю чистый пример из dataset.jsonl.\n")
        shutil.copyfile(CLEAN_EXAMPLE, OUT)
        print(f"Сохранено в {OUT.name}: {sum(1 for line in OUT.read_text(encoding='utf-8').splitlines() if line.strip())} примеров")
        return

    unique = dedupe(rows)
    with open(OUT, "w", encoding="utf-8") as f:
        for r in unique:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Прочитано строк из лога: {len(rows)}")
    print(f"Уникальных примеров: {len(unique)} (отброшено дублей: {len(rows) - len(unique)})")
    print(f"Датасет сохранён: {OUT} ({len(unique)} примеров)")
    print(
        "\nВАЖНО: чем больше КАЧЕСТВЕННЫХ примеров, тем лучше. Но ответы должны быть\n"
        "ПРАВИЛЬНЫМИ. В логах есть ошибки модели — их нужно вычистить вручную.\n"
        "Проверка: ..\\env\\Scripts\\python.exe validate_dataset.py dataset.generated.jsonl"
    )


if __name__ == "__main__":
    main()
