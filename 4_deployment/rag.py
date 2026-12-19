"""
Модуль 4. RAG-ядро сервиса (компактная версия модуля 0).

Мы вынесли его в отдельный модуль, чтобы app.py занимался только веб-частью.
Модель считает llama-server на GPU, эмбеддинги — на CPU.
"""

import os
from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI

import warnings
warnings.filterwarnings("ignore")


LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "qwen2.5-3b-instruct")

SYSTEM_PROMPT = (
    "Ты — ассистент службы поддержки. Отвечай строго по контексту, кратко. "
    "Если ответа нет — скажи 'Недостаточно информации'."
)


class _E5(HuggingFaceEmbeddings):
    def embed_query(self, text):
        return super().embed_query(f"query: {text}")

    def embed_documents(self, texts):
        return super().embed_documents([f"passage: {t}" for t in texts])


class RAG:
    def __init__(self, document_path: str):
        docs = TextLoader(str(document_path), encoding="utf-8").load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400, chunk_overlap=80,
            separators=["\n## ", "\n\n", "\n", ". ", " "],
        )
        chunks = [Document(page_content=c.page_content) for c in splitter.split_documents(docs)]

        self.store = FAISS.from_documents(
            chunks,
            _E5(
                model_name="intfloat/multilingual-e5-small",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            ),
        )
        self.llm = ChatOpenAI(
            base_url=LLAMA_SERVER_URL,
            api_key="sk-no-key-required",
            model=LLM_MODEL_NAME,
            temperature=0.1,
            max_tokens=300,
        )

    def ask(self, query: str, k: int = 3) -> dict:
        chunks = self.store.similarity_search(query, k=k)
        if not chunks:
            return {"answer": "Не удалось найти информацию.", "sources": []}
        context = "\n\n".join(c.page_content for c in chunks)
        messages = [
            ("system", SYSTEM_PROMPT),
            ("human", f"Контекст:\n{context}\n\nВопрос: {query}\n\nОтвет:"),
        ]
        response = self.llm.invoke(messages)
        return {
            "answer": response.content.strip(),
            "sources": [c.page_content for c in chunks],
        }
