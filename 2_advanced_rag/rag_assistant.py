"""
Модуль 2. Продвинутый RAG — гибридный поиск + РЕРАНКИНГ + оценка.

ЧЕМ ЭТОТ МОДУЛЬ ОТЛИЧАЕТСЯ ОТ МОДУЛЯ 0
--------------------------------------
В модуле 0 мы просто брали top-k чанков из гибридного поиска. Здесь мы добавляем
второй этап — РЕРАНКИНГ:

  запрос ──► быстрый поиск (BM25 + вектор) ──► 10 кандидатов
                                                     │
                                                     ▼
                          медленный, но точный реранкер (cross-encoder)
                                                     │
                                                     ▼
                                             лучшие 3 в контекст

ПОЧЕМУ ДВА ЭТАПА:
  - Быстрый поиск (вектор/BM25) масштабируется на тысячи документов, но грубоват.
  - Cross-encoder сравнивает запрос и чанк «в паре» и потому точнее, но медленный —
    поэтому применяем его только к небольшому списку кандидатов.

Реранкер — модель поменьше, считает на CPU и влезает в наши 4 ГБ без проблем.
Саму генерацию по-прежнему делает llama-server на GPU.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI
from sentence_transformers import CrossEncoder

import warnings
warnings.filterwarnings("ignore")


LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "qwen2.5-3b-instruct")

# Мультиязычный cross-encoder (умеет русский), компактный (~470 МБ).
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

SYSTEM_PROMPT = (
    "Ты — ассистент службы поддержки. Отвечай строго на основе предоставленного "
    "контекста, кратко и по делу. Если ответа в контексте нет — скажи "
    "'Недостаточно информации'."
)


class CustomE5Embeddings(HuggingFaceEmbeddings):
    """E5-эмбеддинги с префиксами query:/passage: (подробно — в модуле 0)."""

    def __init__(self, model_name, model_kwargs=None, encode_kwargs=None):
        super().__init__(
            model_name=model_name,
            model_kwargs=model_kwargs or {},
            encode_kwargs=encode_kwargs or {},
        )

    def embed_query(self, text: str):
        return super().embed_query(f"query: {text}")

    def embed_documents(self, texts: list[str]):
        return super().embed_documents([f"passage: {text}" for text in texts])


class AdvancedRAG:
    """RAG с двухэтапным поиском: гибрид-поиск кандидатов → реранкинг."""

    def __init__(
        self,
        document_path: str,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
        candidates: int = 10,   # сколько кандидатов достаёт быстрый поиск
        top_k: int = 3,         # сколько остаётся после реранкинга
    ):
        self.candidates = candidates
        self.top_k = top_k

        self._init_embeddings()
        self._load_documents(document_path, chunk_size, chunk_overlap)
        self._init_retrievers()
        self._init_reranker()
        self._init_llm()

    # ---------- Инициализация ----------

    def _init_embeddings(self):
        self.embedding_model = CustomE5Embeddings(
            model_name="intfloat/multilingual-e5-small",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _load_documents(self, path, chunk_size, chunk_overlap):
        docs = TextLoader(path, encoding="utf-8").load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Режем по заголовкам разделов — чанки получаются осмысленными.
            separators=["\n## ", "\n\n", "\n", ". ", " "],
        )
        self.chunks = splitter.split_documents(docs)
        self.chunk_texts = [c.page_content for c in self.chunks]
        self.docs = [Document(page_content=t) for t in self.chunk_texts]

    def _init_retrievers(self):
        self.bm25 = BM25Retriever.from_documents(self.docs)
        self.bm25.k = self.candidates

        self.vectorstore = FAISS.from_documents(self.docs, self.embedding_model)
        self.vector = self.vectorstore.as_retriever(
            search_kwargs={"k": self.candidates}
        )

        self.hybrid = EnsembleRetriever(
            retrievers=[self.bm25, self.vector],
            weights=[0.5, 0.5],
        )

    def _init_reranker(self):
        """
        Cross-encoder реранкер.

        ЗАЧЕМ: векторный поиск сравнивает запрос и документ по отдельности
        (би-энкодер), а cross-encoder «читает» их вместе — поэтому точнее оценивает
        релевантность. Плата — скорость, поэтому применяем только к кандидатам.
        """
        self.reranker = CrossEncoder(RERANKER_MODEL, max_length=512)

    def _init_llm(self):
        self.llm = ChatOpenAI(
            base_url=LLAMA_SERVER_URL,
            api_key="sk-no-key-required",
            model=LLM_MODEL_NAME,
            temperature=0.1,
            max_tokens=300,
        )

    # ---------- Поиск ----------

    def retrieve_candidates(self, query: str) -> List[Dict]:
        """Первый этап: быстрый гибридный поиск кандидатов."""
        docs = self.hybrid.invoke(query)[: self.candidates]
        return [{"text": d.page_content} for d in docs]

    def rerank(self, query: str, candidates: List[Dict], top_k: Optional[int] = None):
        """
        Второй этап: пересортировать кандидатов реранкером и взять лучшие.

        Возвращаем список с полем 'score' — оценкой релевантности от реранкера.
        """
        top_k = top_k or self.top_k
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.reranker.predict(pairs)
        ranked = [
            {**c, "score": float(s)} for c, s in zip(candidates, scores)
        ]
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:top_k]

    def search(self, query: str, use_rerank: bool = True) -> List[Dict]:
        """
        Полный поиск. use_rerank=False оставляет только быстрый этап —
        удобно, чтобы сравнить «до/после» реранкинга в evaluate.py.
        """
        candidates = self.retrieve_candidates(query)
        if use_rerank:
            return self.rerank(query, candidates)
        return candidates[: self.top_k]

    # ---------- Генерация ----------

    def ask(self, query: str, use_rerank: bool = True) -> Dict:
        chunks = self.search(query, use_rerank=use_rerank)
        if not chunks:
            return {"answer": "Не удалось найти информацию.", "sources": []}

        context = "\n\n".join(c["text"] for c in chunks)
        messages = [
            ("system", SYSTEM_PROMPT),
            ("human", f"Контекст:\n{context}\n\nВопрос: {query}\n\nОтвет:"),
        ]
        try:
            response = self.llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Нет связи с llama-server по {LLAMA_SERVER_URL}. "
                f"Запусти start_server.bat. Ошибка: {exc}"
            ) from exc

        return {"answer": response.content.strip(), "sources": chunks}


if __name__ == "__main__":
    doc = Path(__file__).parent / "document.txt"
    rag = AdvancedRAG(str(doc))

    queries = [
        "Сколько стоит тариф Командный?",
        "За сколько дней можно вернуть деньги?",
        "Как быстро отвечает поддержка на корпоративном тарифе?",
    ]
    for q in queries:
        print(f"\n{'=' * 60}\nВопрос: {q}")
        result = rag.ask(q)
        print(f"Ответ: {result['answer']}")
        print("Топ-источники (с оценкой реранкера):")
        for c in result["sources"]:
            print(f"  • score={c.get('score', 0):+.2f} | {c['text'][:70].strip()}...")
