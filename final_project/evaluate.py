"""
Финальный проект. Оценка качества поиска по документам.

Берём набор вопросов с ожидаемыми ключевыми словами и считаем hit rate @ 6:
доля вопросов, для которых правильный фрагмент попал в top-k поиска.

Почему k=6? При k=4 один вопрос («Сколько стоит тариф Business?») промахивался:
нужный чанк оказывался на 6-м месте. Можешь убедиться: поменяй k на 4 и
перезапусти — будет 88%. Это хороший повод разобраться, как размер k влияет
на полноту контекста.

Запуск:
  python evaluate.py
"""

from pathlib import Path

from assistant import FinalAssistant

QA = [
    {"q": "Сколько стоит тариф Business?", "expect": ["20000"]},
    {"q": "Сколько стоит тариф Team?", "expect": ["5000"]},
    {"q": "Какая скидка при оплате за год?", "expect": ["15"]},
    {"q": "Сколько запросов в месяц на Community?", "expect": ["1000"]},
    {"q": "В течение скольких дней можно вернуть деньги?", "expect": ["14"]},
    {"q": "Какая доступность сервиса для Business (SLA)?", "expect": ["99.9"]},
    {"q": "Сколько ОЗУ нужно минимум?", "expect": ["8"]},
    {"q": "Сколько стоит внедрение «под ключ»?", "expect": ["50000"]},
]


def hit_rate(assistant, k=6):
    hits = 0
    for item in QA:
        results = assistant.search(item["q"], k=k)
        context = " ".join(r["text"] for r in results).lower()
        if any(exp.lower() in context for exp in item["expect"]):
            hits += 1
        else:
            print(f"  ПРОМАХ: {item['q']}")
    return hits / len(QA)


def main():
    docs = Path(__file__).parent / "documents"
    print("Инициализация ассистента...")
    assistant = FinalAssistant(str(docs))

    score = hit_rate(assistant)
    print(f"\nHit rate @ 6: {score:.0%}")
    print("Добавь свои вопросы в QA и посмотри, где поиск ошибается.")


if __name__ == "__main__":
    main()
