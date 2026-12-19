"""
Модуль 5. A/B-сравнение двух вариантов системного промпта.

Это не обучение модели: тот же llama-server, те же вопросы, но два разных
системных промпта. Метод A/B — сначала измерить, потом делать выводы.

Смотрим:
  - сами ответы (качество оцениваем вручную, лучше «слепым» способом);
  - время ответа (секунды);
  - число выходных токенов (usage_metadata от llama-server).

Запуск (модель должна быть запущена на 8080):
  ..\\env\\Scripts\\python.exe ab_compare.py
"""

import os
import time
from pathlib import Path

from langchain_openai import ChatOpenAI

LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "qwen2.5-3b-instruct")

# Один и тот же контекст для обоих вариантов — как в модуле 0. Маленькая
# модель 3B без контекста легко выдумывает определения, а нам нужно сравнивать
# именно стиль ответа, а не способности модели к общим знаниям.
DOCUMENT = Path(__file__).parent.parent / "0_basic_rag" / "document.txt"
CONTEXT = DOCUMENT.read_text(encoding="utf-8")

VARIANTS = {
    "A — кратко": (
        "Ты — технический ассистент. Отвечай на вопрос строго одним предложением, "
        "без приветствий и вступлений. Опирайся только на предоставленный контекст. "
        "Пиши только по-русски."
    ),
    "B — подробно": (
        "Ты — терпеливый преподаватель для новичков. Объясни ответ в 3–5 "
        "предложениях, простыми словами, и приведи один короткий пример. "
        "Опирайся только на предоставленный контекст. Пиши только по-русски."
    ),
}

QUESTIONS = [
    "Какими языками программирования владеет Иван?",
    "Какой опыт работы у Ивана?",
    "Где Иван получил образование?",
]


def ask(llm, system_prompt, question):
    """Один вызов модели. Возвращает (ответ, секунды, выходные токены)."""
    start = time.perf_counter()
    response = llm.invoke(
        [
            ("system", system_prompt),
            ("human", f"Контекст:\n{CONTEXT}\n\nВопрос: {question}\n\nОтвет:"),
        ]
    )
    elapsed = time.perf_counter() - start
    usage = getattr(response, "usage_metadata", None) or {}
    return response.content.strip(), elapsed, usage.get("output_tokens", 0)


def main():
    llm = ChatOpenAI(
        base_url=LLAMA_SERVER_URL,
        api_key="sk-no-key-required",
        model=LLM_MODEL_NAME,
        temperature=0.1,
        max_tokens=300,
    )

    stats = {name: {"sec": [], "tokens": [], "chars": []} for name in VARIANTS}

    try:
        for q in QUESTIONS:
            print("\n" + "=" * 72)
            print("Вопрос:", q)
            for name, prompt in VARIANTS.items():
                answer, elapsed, tokens = ask(llm, prompt, q)
                print(f"\n--- {name} ---")
                print(answer)
                print(f"(время: {elapsed:.2f} с, токенов на выходе: {tokens}, символов: {len(answer)})")
                stats[name]["sec"].append(elapsed)
                stats[name]["tokens"].append(tokens)
                stats[name]["chars"].append(len(answer))
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"\nНе удалось получить ответ от {LLAMA_SERVER_URL}.\n"
            f"Запусти llama-server (см. корневой README).\nОшибка: {exc}"
        ) from exc

    print("\n" + "=" * 72)
    print("Сводка (среднее по вопросам):")
    for name in VARIANTS:
        s = stats[name]
        n = len(s["sec"])
        print(
            f"  {name:<14} время {sum(s['sec']) / n:.2f} с | "
            f"токенов {sum(s['tokens']) / n:.0f} | символов {sum(s['chars']) / n:.0f}"
        )

    print(
        "\nОба варианта получили один и тот же контекст (резюме Ивана из модуля 0).\n"
        "Важно: это не оценка качества. Длина и скорость — только измеренные\n"
        "величины. Качество сравнивай вручную и вслепую: закрой названия\n"
        "вариантов, поставь каждому ответу оценку 1–5 по критериям (понятность,\n"
        "точность, полезность для новичка) и только потом смотри, кто победил."
    )


if __name__ == "__main__":
    main()
