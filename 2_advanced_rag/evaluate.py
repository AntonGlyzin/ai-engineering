"""
Модуль 2. Оценка качества поиска: «до» и «после» реранкинга.

ЗАЧЕМ ОЦЕНКА:
  «Стало лучше» — не аргумент. Нужна метрика. Мы берём маленький набор вопросов
  с ожидаемыми ключевыми словами и считаем, попал ли правильный чанк в контекст.

МЕТРИКА (hit rate @ k):
  доля вопросов, для которых хотя бы один из top-k чанков содержит ожидаемое слово.

Запуск:
  python evaluate.py
"""

from pathlib import Path

from rag_assistant import AdvancedRAG


# Мини-датасет: вопрос → слова, которые ОБЯЗАТЕЛЬНО должны быть в правильном чанке.
# В реальном проекте такой набор собирают вручную (golden set).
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


def hit_rate(rag: AdvancedRAG, use_rerank: bool, top_k: int = 3) -> float:
    """Доля вопросов, где правильный ответ нашёлся в top-k чанках."""
    hits = 0
    for item in QA:
        chunks = rag.search(item["q"], use_rerank=use_rerank)[:top_k]
        context = " ".join(c["text"] for c in chunks).lower()
        if any(exp.lower() in context for exp in item["expect"]):
            hits += 1
    return hits / len(QA)


def main():
    doc = Path(__file__).parent / "document.txt"
    print("Инициализация RAG (эмбеддинги, индекс, реранкер)...")
    rag = AdvancedRAG(str(doc), candidates=10, top_k=3)

    baseline = hit_rate(rag, use_rerank=False)
    reranked = hit_rate(rag, use_rerank=True)

    print("\nРезультаты (hit rate @ 3):")
    print(f"  Без реранкинга : {baseline:.0%}")
    print(f"  С реранкингом  : {reranked:.0%}")
    delta = (reranked - baseline) * 100
    print(f"  Изменение      : {delta:+.0f} п.п.")

    print("\nПопробуй поменять candidates (10 → 20) и top_k — как это влияет на метрику?")


if __name__ == "__main__":
    main()
