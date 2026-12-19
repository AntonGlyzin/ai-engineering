"""
«Под капотом»: как выглядел бы запуск LLM напрямую через transformers.

ЗАЧЕМ ЭТОТ ФАЙЛ:
  Основной код модуля (rag_assistant.py) общается с llama-server по HTTP — так мы
  используем видеокарту. Но полезно один раз увидеть, что происходит «внутри»:
  как модель загружается в память и генерирует токены.

ВАЖНО (почему это отдельный файл, а не основной путь):
  На нашей машине (AMD RX 580, Windows) `device_map="cpu"` — это НЕ выбор, а
  вынужденность: PyTorch не умеет AMD-видеокарты под Windows. То есть этот код
  работает, но считает на CPU — медленно. Для реальной работы используй llama-server.

Запуск (по желанию, только чтобы посмотреть):
  python under_the_hood.py
"""

from pathlib import Path
import torch


def demo():
    # Импортируем тяжёлые библиотеки ВНУТРИ функции: тогда основной код модуля
    # не тянет torch/transformers, если они не нужны.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen2.5-3B-Instruct"

    # Кэш моделей — рядом с репозиторием, чтобы не забивать системный диск.
    cache_dir = Path(__file__).parent.parent / "models"

    print("Загрузка токенизатора...")
    # Токенизатор превращает текст в последовательность токенов (чисел).
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)

    print("Загрузка весов модели (это долго на CPU)...")
    # ВАЖНО: dtype=float32 и device_map="cpu" — модель считает на процессоре.
    # На GPU мы это делаем через llama-server (Vulkan), а не здесь.
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        device_map="cpu",
        cache_dir=cache_dir,
    )

    # Собираем диалог в формате чата, который понимает Qwen.
    messages = [
        {"role": "system", "content": "Ты — полезный ассистент. Отвечай кратко."},
        {"role": "user", "content": "Что такое квантование модели в двух словах?"},
    ]

    # apply_chat_template добавляет служебные токены (<|im_start|> и т.п.),
    # без которых модель не поймёт, где чей ход.
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([prompt], return_tensors="pt")

    print("Генерация (на CPU это может занять минуты)...")
    with torch.no_grad():  # нам не нужны градиенты — мы не обучаем, только генерируем
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,        # жадная генерация: детерминированный ответ
            pad_token_id=tokenizer.eos_token_id,
        )

    # Отрезаем от результата исходный промпт, оставляя только «новый» ответ модели.
    answer = tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True
    )
    print("\nОтвет модели:")
    print(answer.strip())


if __name__ == "__main__":
    demo()
