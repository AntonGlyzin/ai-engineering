"""
Модуль 5. Сборка датасета для дообучения из логов запросов.

ЗАЧЕМ ЭТОТ ШАГ:
  Хороший датасет — 90% успеха дообучения. Логи (модуль 1) — бесплатный источник
  реальных вопросов и ответов. Здесь мы превращаем их в формат для fine-tuning.

ФОРМАТ (instruction tuning): одна строка JSON на пример
  {"instruction": "<вопрос>", "response": "<правильный ответ>"}

Запуск:
  python build_dataset.py
"""

import json
from pathlib import Path

BASE = Path(__file__).parent
# Логи модуля 1 — реальные запросы пользователей.
LOG_FILE = BASE.parent / "1_llm_control" / "logs" / "requests.log"
OUT = BASE / "dataset.jsonl"

# Если логов ещё нет — показываем пример, чтобы был виден формат.
SAMPLE = [
    {"instruction": "Сколько стоит тариф Командный?",
     "response": "700 рублей за пользователя в месяц."},
    {"instruction": "За сколько дней можно вернуть деньги?",
     "response": "В течение 14 дней с момента оплаты."},
]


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
                rows.append({"instruction": q, "response": a})
    return rows


def main():
    rows = load_from_logs()
    if rows is None:
        print(f"Лог не найден: {LOG_FILE}")
        print("Сначала поработай с модулем 1, чтобы накопить запросы. Пока пишу пример.\n")
        rows = SAMPLE
    else:
        print(f"Загружено записей из лога: {len(rows)}")

    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Датасет сохранён: {OUT} ({len(rows)} примеров)")
    print("\nВАЖНО: чем больше КАЧЕСТВЕННЫХ примеров, тем лучше. Но ответы должны быть")
    print("ПРАВИЛЬНЫМИ. В логах есть ошибки модели — их нужно вычистить вручную.")


if __name__ == "__main__":
    main()
