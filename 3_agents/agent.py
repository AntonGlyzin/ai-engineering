"""
Модуль 3. Агент с инструментами (function calling) — локально.

ИДЕЯ АГЕНТА
-----------
Обычный RAG-ассистент отвечает один раз. Агент умеет ДЕЛАТЬ ШАГИ:
он может вызвать инструмент, посмотреть результат и решить, что делать дальше.

Цикл (это и есть «агентность»):

    вопрос → модель думает
              ├─ нужен инструмент? → выполняем → возвращаем результат модели → снова думает
              └─ инструмент не нужен → финальный ответ

Мы реализуем цикл ВРУЧНУЮ, чтобы было видно каждый шаг. В продакшене это часто
прячут за готовым AgentExecutor из LangChain — но принцип тот же.

Модель считает llama-server на GPU. Инструменты выполняются в нашем Python-коде.
"""

import os
import sys
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI

from tools import build_tools

import warnings
warnings.filterwarnings("ignore")


LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "qwen2.5-3b-instruct")

SYSTEM_PROMPT = (
    "Ты — ассистент магазина «Гаджет-Мастер». У тебя есть два инструмента: "
    "search_knowledge_base (поиск по базе знаний) и calculator (калькулятор).\n"
    "ПРАВИЛА:\n"
    "1. Если вопрос касается доставки, цен, гарантии, возврата, оплаты или режима "
    "работы — СНАЧАЛА вызови search_knowledge_base и узнай условия. Не отвечай "
    "по памяти и не придумывай цены и условия.\n"
    "2. Для любых вычислений (в том числе стоимости доставки) используй calculator.\n"
    "3. Отвечай кратко и только по фактам из базы знаний."
)


class KnowledgeBase:
    """Мини-RAG для инструмента поиска (гибрид BM25 + вектор, как в модуле 0)."""

    class _E5(HuggingFaceEmbeddings):
        def embed_query(self, text):
            return super().embed_query(f"query: {text}")

        def embed_documents(self, texts):
            return super().embed_documents([f"passage: {t}" for t in texts])

    def __init__(self, path):
        docs = TextLoader(path, encoding="utf-8").load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400, chunk_overlap=80,
            separators=["\n## ", "\n\n", "\n", ". ", " "],
        )
        chunks = [Document(page_content=c.page_content) for c in splitter.split_documents(docs)]

        bm25 = BM25Retriever.from_documents(chunks)
        bm25.k = 4
        vec = FAISS.from_documents(
            chunks,
            self._E5(
                model_name="intfloat/multilingual-e5-small",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            ),
        ).as_retriever(search_kwargs={"k": 4})

        self.retriever = EnsembleRetriever(retrievers=[bm25, vec], weights=[0.5, 0.5])

    def search(self, query, k=3):
        docs = self.retriever.invoke(query)[:k]
        return [{"text": d.page_content} for d in docs]


def run_agent(question: str, llm_with_tools, tools_by_name, max_steps: int = 6) -> str:
    """
    Ручной цикл агента (ReAct-подобный).

    max_steps — предохранитель: агент не должен «зациклиться» бесконечно.
    """
    messages = [("system", SYSTEM_PROMPT), ("human", question)]

    for step in range(1, max_steps + 1):
        print(f"\n--- Шаг {step}: спрашиваем модель ---")
        ai = llm_with_tools.invoke(messages)
        messages.append(ai)

        # Если модель НЕ просит инструмент — это финальный ответ.
        if not ai.tool_calls:
            return ai.content.strip()

        # Иначе выполняем каждый запрошенный инструмент.
        for call in ai.tool_calls:
            name = call["name"]
            args = call["args"]
            print(f"    модель просит: {name}({args})")

            tool = tools_by_name.get(name)
            if tool is None:
                result = f"Инструмент '{name}' не найден."
            else:
                try:
                    result = tool.invoke(args)
                except Exception as exc:  # noqa: BLE001
                    # Ошибка инструмента не должна ронять весь цикл агента:
                    # возвращаем её модели, чтобы она могла исправить аргументы.
                    result = f"Ошибка инструмента '{name}': {exc}"

            # Возвращаем результат модели как сообщение инструмента.
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "Не удалось прийти к ответу за отведённое число шагов."


def main():
    doc = Path(__file__).parent / "document.txt"
    print("Строим базу знаний...")
    kb = KnowledgeBase(str(doc))

    tools = build_tools(kb)
    tools_by_name = {t.name: t for t in tools}

    llm = ChatOpenAI(
        base_url=LLAMA_SERVER_URL,
        api_key="sk-no-key-required",
        model=LLM_MODEL_NAME,
        temperature=0.1,
    )
    # bind_tools «рассказывает» модели, какие функции ей доступны.
    llm_with_tools = llm.bind_tools(tools)

    # Три базовых вопроса: поиск, калькулятор и снова поиск. На них агент
    # работает надёжно, и видно каждый шаг.
    questions = [
        "Какая гарантия на ноутбуки?",
        "Сколько будет 128 * 47?",
        "Если я куплю товар за 35000 в рассрочку на 6 месяцев, сколько платить в месяц?",
    ]

    # А это «испытание» для смелых: вопрос требует поиска условий доставки
    # и расчёта. Маленькая модель 3B часто ошибается — запусти и разберись,
    # почему (см. README, эксперимент про доставку).
    #   ..\env\Scripts\python.exe agent.py --challenge
    CHALLENGE = (
        "Сколько будет стоить доставка 3 товаров по 4000 рублей каждый "
        "курьером по Москве?"
    )
    if "--challenge" in sys.argv:
        questions = [CHALLENGE]

    for q in questions:
        print(f"\n{'=' * 60}\nВопрос: {q}")
        answer = run_agent(q, llm_with_tools, tools_by_name)
        print(f"\nОтвет: {answer}")


if __name__ == "__main__":
    main()
