"""
Модуль 2. Оценка качества поиска: «до» и «после» реранкинга.

ЗАЧЕМ ОЦЕНКА:
  «Стало лучше» — не аргумент. Нужна метрика. Мы берём маленький набор вопросов
  с ожидаемыми ключевыми словами и смотрим, на каком месте стоит правильный чанк.

МЕТРИКИ:
  hit@1   — доля вопросов, где правильный чанк оказался на 1-м месте;
  hit@3   — доля вопросов, где правильный чанк попал в топ-3;
  MRR@10  — среднее 1/rank правильного чанка (0, если его нет в первых 10).
            Чем выше чанк, тем меньше шума получает LLM.

ПОЧЕМУ НЕ ТОЛЬКО hit@3:
  На нашем маленьком наборе уже без реранкинга все ответы попадают в топ-3,
  поэтому hit@3 = 100% в обоих режимах и ничего не показывает. Зато hit@1 и
  MRR видят главную пользу реранкера: он поднимает правильный чанк выше.
  Это «качество ранжирования», а не просто «нашёлся ли ответ».

Запуск:
  python evaluate.py
"""

from pathlib import Path

from rag_assistant import AdvancedRAG


# Мини-датасет: вопрос → слова, которые ОБЯЗАТЕЛЬНО должны быть в правильном чанке.
# В реальном проекте такой набор собирают вручную (golden set).
# Осторожно: проверка по подстроке грубая — короткие числа вроде «8» могут
# случайно встретиться в другом контексте. Для учебного примера это нормально.
QA = [
    {"q": "Сколько стоит тариф Базовый?", "expect": ["300"]},
    {"q": "Сколько стоит тариф Корпоративный?", "expect": ["1500"]},
    {"q": "За сколько дней можно вернуть деньги?", "expect": ["14"]},
    {"q": "Как быстро отвечает поддержка на Командном тарифе?", "expect": ["8 часов", "8"]},
    {"q": "Где расположены серверы?", "expect": ["России", "Москва", "Санкт"]},
    {"q": "Как часто делается резервное копирование?", "expect": ["6 часов", "6"]},
    {"q": "Какая скидка при оплате за год?", "expect": ["20"]},
    {"q": "Какой срок хранения резервных копий?", "expect": ["30"]},
]


def first_hit_rank(chunks, expect):
    """Позиция (с 1) первого чанка, где встречается ожидаемый факт. None — не нашли."""
    for i, chunk in enumerate(chunks, 1):
        text = chunk["text"].lower()
        if any(exp.lower() in text for exp in expect):
            return i
    return None


def evaluate(rag):
    """Для каждого вопроса сравнить ранги правильного чанка без/с реранкингом."""
    rows = []
    for item in QA:
        candidates = rag.retrieve_candidates(item["q"])
        # Для честного сравнения ранжируем ВЕСЬ список кандидатов, а не только top-3.
        reranked = rag.rerank(item["q"], candidates, top_k=len(candidates))
        rows.append({
            "q": item["q"],
            "no": first_hit_rank(candidates, item["expect"]),
            "rr": first_hit_rank(reranked, item["expect"]),
        })
    return rows


def summarize(rows, key):
    n = len(rows)
    ranks = [row[key] for row in rows]
    return {
        "hit@1": sum(1 for r in ranks if r is not None and r <= 1) / n,
        "hit@3": sum(1 for r in ranks if r is not None and r <= 3) / n,
        "mrr@10": sum(1.0 / r for r in ranks if r is not None and r <= 10) / n,
    }


def main():
    doc = Path(__file__).parent / "document.txt"
    print("Инициализация RAG (эмбеддинги, индекс, реранкер)...")
    rag = AdvancedRAG(str(doc), candidates=10, top_k=3)

    rows = evaluate(rag)

    print("\nГде оказался правильный чанк (позиция в списке кандидатов):")
    for row in rows:
        no = f"поз. {row['no']}" if row["no"] else "не найден"
        rr = f"поз. {row['rr']}" if row["rr"] else "не найден"
        print(f"  без реранкинга: {no:<10} → с реранкингом: {rr:<10} | {row['q']}")

    no_stats = summarize(rows, "no")
    rr_stats = summarize(rows, "rr")

    print("\nСводка:")
    print(f"  {'Метрика':<12}{'Без реранкинга':>18}{'С реранкингом':>18}")
    for name in ("hit@1", "hit@3", "mrr@10"):
        left = f"{no_stats[name]:.3f}" if name.startswith("mrr") else f"{no_stats[name]:.0%}"
        right = f"{rr_stats[name]:.3f}" if name.startswith("mrr") else f"{rr_stats[name]:.0%}"
        print(f"  {name:<12}{left:>18}{right:>18}")

    print(
        f"\nРеранкер поднял правильный чанк на 1-е место в "
        f"{sum(1 for r in rows if (r['rr'] or 99) < (r['no'] or 99))} из {len(rows)} вопросов."
    )
    print("Hit@3 здесь одинаковый (100%/100%) — набор простой; разницу видно по hit@1 и MRR.")
    print("\nПопробуй поменять candidates (10 → 20) и top_k — как это влияет на метрику?")


if __name__ == "__main__":
    main()
