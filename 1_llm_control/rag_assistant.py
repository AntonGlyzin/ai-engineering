"""
Модуль 1. Управление LLM — локально, через llama-server.

ЧЕМ ЭТОТ МОДУЛЬ ОТЛИЧАЕТСЯ ОТ МОДУЛЯ 0
--------------------------------------
В модуле 0 модель была «зашита» в код. Здесь мы выносим её настройки в config.yaml
и учимся управлять поведением модели: параметрами генерации, выбором профиля,
логированием запросов.

ГЛАВНАЯ ИДЕЯ (та же, что в модуле 0): модель считает отдельный процесс llama-server
на видеокарте, а мы общаемся с ним по OpenAI-совместимому HTTP API. Поэтому «сменить
модель» = поменять base_url в конфиге, а не переписывать код.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI

import warnings
warnings.filterwarnings("ignore")


SYSTEM_PROMPT = (
    "Ты — ассистент, который отвечает на вопросы строго на основе предоставленного "
    "контекста. Если в контексте нет ответа, скажи 'Недостаточно информации'."
)


class CustomE5Embeddings(HuggingFaceEmbeddings):
    """Обёртка E5-эмбеддингов: добавляет префиксы query:/passage: (см. модуль 0)."""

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


class RAGAssistant:
    """RAG-ассистент, управляемый конфигом (профиль модели + параметры)."""

    def __init__(
        self,
        document_path: str,
        model_config: Dict[str, Any],
        config_model: str,
        embedding_model_name: str = "intfloat/multilingual-e5-small",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        # Профиль модели из config.yaml.
        self.config_model = config_model
        self.model_config = model_config
        self.model_name = model_config["name"]
        self.base_url = model_config["base_url"]
        # Базовые параметры генерации (их можно переопределить на лету).
        self.default_params = dict(model_config.get("params", {}))

        # 1) Эмбеддинги (CPU), 2) документ, 3) индексы, 4) клиент к модели.
        self._init_embeddings(embedding_model_name)
        self._load_documents(document_path, chunk_size, chunk_overlap)
        self._init_retrievers()
        self._init_llm()

        # Логирование запросов — «чёрный ящик» для будущей оптимизации (модуль 5).
        self.log_file = Path(__file__).parent / "logs" / "requests.log"
        self.log_file.parent.mkdir(exist_ok=True)
        self.total_cost = 0.0

    # ---------- Инициализация ----------

    def _init_embeddings(self, model_name):
        self.embedding_model = CustomE5Embeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _load_documents(self, path, chunk_size, chunk_overlap):
        loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Для резюме режем по разделам: так чанк = законченная секция.
            separators=["\n---\n", "\n## ", "\n### ", "\n- ", "\n", ". "],
        )
        self.chunks = splitter.split_documents(docs)
        self.chunk_texts = [c.page_content for c in self.chunks]
        self.docs = [Document(page_content=text) for text in self.chunk_texts]

    def _init_retrievers(self):
        # Гибридный поиск: BM25 (слова) + вектор (смысл). Подробно — в модуле 0.
        self.bm25_retriever = BM25Retriever.from_documents(self.docs)
        self.bm25_retriever.k = 4

        self.vectorstore = FAISS.from_documents(self.docs, self.embedding_model)
        self.vector_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})

        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            # Как и в модуле 0: чуть больше веса смыслу. На вопросе «Где работал
            # Иван?» равные веса поднимали в топ лишние контакты.
            weights=[0.3, 0.7],
        )

    def _init_llm(self):
        """
        Клиент к локальному llama-server.

        Здесь мы НЕ загружаем модель в память Python — она уже запущена отдельным
        процессом. Мы лишь задаём адрес (base_url) и параметры генерации.
        """
        self.llm = ChatOpenAI(
            base_url=self.base_url,
            api_key="sk-no-key-required",  # llama-server не проверяет ключ
            model=self.model_name,
            **self.default_params,
        )

    # ---------- Логирование ----------

    def _log_request(self, query: str, answer: str, cost: float, tokens: Dict):
        """
        Пишем каждый запрос в JSONL-файл.

        ЗАЧЕМ ЛОГИРОВАТЬ ЛОКАЛЬНЫЕ ЗАПРОСЫ, ЕСЛИ ОНИ БЕСПЛАТНЫ:
          - видно, какие вопросы задают (что улучшать);
          - видно, сколько токенов уходит (скорость/размер контекста);
          - из логов позже собирают датасет для дообучения (модуль 5).
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "model": self.model_name,
            "query": query,
            "answer": answer[:500],  # обрезаем, чтобы файл не распухал
            "cost": cost,
            "tokens": tokens,
            "total_cost": self.total_cost + cost,
        }
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    # ---------- Поиск и генерация ----------

    def search(self, query: str, k: int = 3) -> List[Dict]:
        docs = self.ensemble_retriever.invoke(query)[:k]
        return [{"text": doc.page_content} for doc in docs]

    def ask(
        self,
        query: str,
        k: int = 5,
        override_params: Optional[Dict] = None,
    ) -> Dict:
        """
        Ответ на вопрос с использованием RAG.

        Args:
            query: вопрос пользователя
            k: сколько чанков подложить в контекст
            override_params: параметры генерации, переопределяющие конфиг
        Returns:
            dict: answer, sources, cost, tokens, total_cost
        """
        context_chunks = self.search(query, k)
        if not context_chunks:
            return {
                "answer": "Не удалось найти релевантную информацию.",
                "sources": [],
                "cost": 0.0,
                "tokens": {},
                "total_cost": self.total_cost,
            }

        context = "\n\n".join(chunk["text"] for chunk in context_chunks)
        messages = [
            ("system", SYSTEM_PROMPT),
            ("human", f"Контекст:\n{context}\n\nВопрос: {query}\n\nОтвет:"),
        ]

        answer, tokens, cost = self._generate(messages, override_params)

        self.total_cost += cost
        self._log_request(query, answer, cost, tokens)

        return {
            "answer": answer,
            "sources": context_chunks,
            "cost": cost,
            "tokens": tokens,
            "total_cost": self.total_cost,
        }

    @staticmethod
    def _normalize_params(params: Optional[Dict]) -> Dict:
        """
        Приводим имена параметров к формату OpenAI-совместимого API.

        ЗАЧЕМ: разные интерфейсы называют одно и то же по-разному.
          - Веб-форма присылает `max_new_tokens`, а ChatOpenAI ждёт `max_tokens`.
          - `do_sample` (флаг из transformers) в HTTP-API не существует — убираем.
        """
        p = dict(params or {})
        if "max_new_tokens" in p:
            p["max_tokens"] = p.pop("max_new_tokens")
        p.pop("do_sample", None)
        return p

    def _generate(self, messages: List, override_params: Optional[Dict] = None):
        """
        Генерация ответа локальной моделью.

        Возвращает (текст, токены, стоимость). У локальной модели стоимость = 0,
        но токены считаем — это полезная привычка для облачного мира.
        """
        params = self._normalize_params(override_params)

        # bind(**params) создаёт «версию» клиента с другими параметрами генерации,
        # не трогая базовый объект. Это безопасный способ менять температуру и т.п.
        llm = self.llm.bind(**params) if params else self.llm

        try:
            response = llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Не удалось связаться с локальной моделью.\n"
                f"Проверь, что llama-server запущен по адресу {self.base_url}\n"
                f"Исходная ошибка: {exc}"
            ) from exc

        # usage_metadata — стандартное поле LangChain с числом токенов.
        usage = getattr(response, "usage_metadata", None) or {}
        tokens = {
            "input": usage.get("input_tokens", 0),
            "output": usage.get("output_tokens", 0),
        }
        return response.content.strip(), tokens, 0.0


def create_assistant_from_config(
    document_path: str,
    model_name: str = "qwen3b",
    config_path: str = "config.yaml",
) -> RAGAssistant:
    """
    Создать ассистента по профилю из config.yaml.

    Именно эта функция делает код «управляемым»: чтобы поменять модель или
    параметры — правим YAML, а не Python.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    models = config.get("models", {})
    if model_name not in models:
        raise KeyError(
            f"Профиль '{model_name}' не найден в {config_path}. "
            f"Доступные: {', '.join(models)}"
        )

    return RAGAssistant(document_path, models[model_name], model_name)
