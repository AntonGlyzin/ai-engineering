"""
Модуль 0. Базовый RAG-ассистент — локально, через llama-server.

ГЛАВНАЯ ИДЕЯ МОДУЛЯ
-------------------
Мы НЕ считаем языковую модель внутри Python. Модель запущена отдельным процессом
(`llama-server` с бэкендом Vulkan) и общается с нашим кодом по HTTP.

Почему так, а не «import torch»:
  - На этой машине (AMD RX 580, Windows) PyTorch не умеет использовать видеокарту:
    ROCm не поддерживает архитектуру gfx803, а официальных AMD-колёс под Windows нет.
  - llama.cpp умеет считать на GPU через Vulkan — поэтому именно он «достаёт»
    видеокарту. А Python лишь спрашивает результат по сети.

Схема пайплайна RAG:
  документ -> чанки -> эмбеддинги -> индекс (FAISS + BM25)
           -> поиск похожих чанков -> контекст -> LLM -> ответ

Запуск сервера модели (в отдельном окне), см. start_server.bat:
  ..\\tools\\llama.cpp\\llama-server.exe -m ..\\models\\qwen2.5-3b-instruct-q4_k_m.gguf -ngl 99 -c 4096
"""

import os
from pathlib import Path

# --- Загрузка документа ---
from langchain_community.document_loaders import TextLoader

# --- Разбиение текста на чанки ---
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Обёртка над чанком (текст + метаданные) ---
from langchain_core.documents import Document

# --- Эмбеддинги (считаются на CPU, модель маленькая) ---
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- Векторный индекс (FAISS) и «поисковики» ---
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

# --- Клиент к локальному llama-server (OpenAI-совместимый API) ---
from langchain_openai import ChatOpenAI

# --- Подавляем шумные предупреждения сторонних библиотек ---
import warnings
warnings.filterwarnings("ignore")


# Адрес локального сервера модели. Можно переопределить переменной окружения,
# если запустил llama-server на другом порту.
LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1")

# Имя модели. llama-server по умолчанию отвечает на любой model-идентификатор,
# поэтому строка здесь — «ярлык» для читаемости, а не строгое имя.
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "qwen2.5-3b-instruct")

# Системный промпт — «правила игры» для модели. Мы жёстко требуем отвечать ТОЛЬКО
# по контексту: это главный приём борьбы с галлюцинациями в RAG.
SYSTEM_PROMPT = (
    "Ты — ассистент, который отвечает на вопросы строго на основе предоставленного "
    "контекста. Если в контексте нет ответа, скажи 'Недостаточно информации'."
)


class CustomE5Embeddings(HuggingFaceEmbeddings):
    """
    Обёртка над эмбеддинг-моделью E5.

    ЗАЧЕМ ОНА НУЖНА:
      Модели семейства E5 (multilingual-e5-small) обучены со специальными префиксами:
      запрос помечается как 'query: ', а документ как 'passage: '.
      Без этих префиксов качество поиска заметно падает — модель «не понимает»,
      что перед ней: вопрос или фрагмент текста.
    """

    def __init__(self, model_name, model_kwargs=None, encode_kwargs=None):
        super().__init__(
            model_name=model_name,
            model_kwargs=model_kwargs or {},
            encode_kwargs=encode_kwargs or {},
        )

    def embed_query(self, text: str):
        # Запрос пользователя получает префикс 'query: '.
        return super().embed_query(f"query: {text}")

    def embed_documents(self, texts: list[str]):
        # Каждый чанк документа получает префикс 'passage: '.
        return super().embed_documents([f"passage: {text}" for text in texts])


class RAGAssistant:
    """RAG-ассистент: поиск по документу + генерация ответа локальной моделью."""

    # k=4 — эмпирически подобранное значение для нашего резюме: при k=3
    # вопрос «Где работал Иван?» не получал чанк с опытом работы.
    def __init__(self, document_path, chunk_size=500, chunk_overlap=100, k=4):
        # 1) Подключаемся к локальной модели (это НЕ загрузка модели — она уже запущена).
        self._init_llm()

        # 2) Готовим модель эмбеддингов (превращает текст в векторы).
        self._init_embeddings()

        # 3) Загружаем документ и режем на чанки.
        self._load_and_split(document_path, chunk_size, chunk_overlap)

        # 4) Строим поисковые индексы.
        self._init_retrievers()

        # Сколько чанков подкладывать в контекст по умолчанию.
        self.default_k = k

    def _init_llm(self):
        """
        Клиент к llama-server.

        ЗАЧЕМ ChatOpenAI, а не transformers:
          llama-server отдаёт API, совместимый с OpenAI (/v1/chat/completions).
          LangChain умеет говорить на этом языке. В итоге код НЕ ЗАВИСИТ от того,
          где живёт модель — на нашей видеокарте или в облаке: меняется только URL.
          Это и есть «переключатель» локальное/облачное.

        ВАЖНО: модель должна быть уже запущена (start_server.bat). Если сервер не
        отвечает, при первом запросе будет ошибка соединения — это нормально и
        объяснено в подсказке ниже.
        """
        self.llm = ChatOpenAI(
            base_url=LLAMA_SERVER_URL,
            # llama-server не проверяет ключ, но клиент OpenAI требует непустую строку.
            api_key="sk-no-key-required",
            model=LLM_MODEL_NAME,
            temperature=0.1,   # почти детерминированно: нам нужны факты, а не фантазии
            max_tokens=256,    # ограничиваем длину ответа (скорость + предсказуемость)
        )

    def _init_embeddings(self):
        """
        Модель эмбеддингов считает на CPU.

        Почему CPU — это нормально: модель крошечная (десятки мегабайт), а узкое
        место RAG — генерация LLM, а не эмбеддинги. Гонять её на GPU смысла нет.
        """
        self.embedding_model = CustomE5Embeddings(
            model_name="intfloat/multilingual-e5-small",
            model_kwargs={"device": "cpu"},
            # Нормализуем векторы: тогда сравнение по косинусу = по скалярному
            # произведению, и FAISS работает корректно и быстро.
            encode_kwargs={"normalize_embeddings": True},
        )

    def _load_and_split(self, document_path, chunk_size, chunk_overlap):
        """
        Загрузка документа и разбиение на чанки.

        ЗАЧЕМ ЧАНКИ:
          Весь документ в промпт не влезет (ограничен контекст) и это дорого/шумно.
          Мы режем текст на куски и ищем только самые релевантные.

        ЗАЧЕМ ПЕРЕКРЫТИЕ (chunk_overlap):
          Иначе смысл может «разорваться» на границе двух чанков. Перекрытие
          сохраняет связь между соседними кусками.
        """
        loader = TextLoader(document_path, encoding="utf-8")
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Порядок разделителей: сначала пробуем резать по абзацам, потом по строкам,
            # по предложениям и только в крайнем случае — посимвольно. Так чанки
            # остаются «осмысленными».
            separators=["\n\n", "\n", ".", " ", ""],
        )
        self.chunks = splitter.split_documents(docs)

        # Приводим чанки к единому виду Document(page_content=...). Нужно для BM25,
        # которому метаданные не важны.
        self.chunk_texts = [c.page_content for c in self.chunks]
        self.docs = [Document(page_content=text) for text in self.chunk_texts]

    def _init_retrievers(self):
        """
        Создаём ДВА поисковика и объединяем их (гибридный поиск).

        Почему два:
          - BM25 ищет по точным словам (хорош для имён, кодов, терминов).
          - Векторный поиск ищет по смыслу (хорош для перефразировок).
          Вместе они покрывают случаи, где каждый по отдельности проваливается.
        """
        # Поиск по ключевым словам (BM25).
        self.bm25_retriever = BM25Retriever.from_documents(self.docs)
        self.bm25_retriever.k = 4

        # Векторный индекс FAISS по эмбеддингам.
        self.vectorstore = FAISS.from_documents(self.docs, self.embedding_model)
        self.vector_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})

        # Гибрид: складываем результаты обоих поисковиков.
        # Чуть больше веса смыслу (0.7), чем ключевым словам (0.3): на нашем
        # резюме равные веса поднимали в топ лишние чанки с контактами.
        # Это не догма — поменяй веса в эксперименте и сравни выдачу.
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[0.3, 0.7],
        )

    def search(self, query, k=3):
        """Возвращает k самых релевантных чанков по запросу."""
        docs = self.ensemble_retriever.invoke(query)
        docs = docs[:k]  # оставляем только top-k
        return [
            {
                "text": doc.page_content,
                "metadata": getattr(doc, "metadata", {}),
            }
            for doc in docs
        ]

    def ask(self, query, k=None):
        """
        Полный цикл RAG: поиск контекста -> промпт -> ответ модели.

        Возвращает dict: {'answer': str, 'sources': list}.
        """
        k = k or self.default_k

        # Шаг 1. Находим релевантные чанки.
        context_chunks = self.search(query, k=k)
        if not context_chunks:
            return {"answer": "Не удалось найти релевантную информацию.", "sources": []}

        # Шаг 2. Склеиваем найденные чанки в единый контекст.
        context = "\n\n".join(chunk["text"] for chunk in context_chunks)

        # Шаг 3. Формируем сообщения в формате чата.
        #    Системное сообщение задаёт правила, пользовательское несёт данные+вопрос.
        messages = [
            ("system", SYSTEM_PROMPT),
            ("human", f"Контекст:\n{context}\n\nВопрос: {query}\n\nОтвет:"),
        ]

        # Шаг 4. Отправляем в модель (она живёт за HTTP-эндпоинтом llama-server).
        try:
            response = self.llm.invoke(messages)
        except Exception as exc:  # noqa: BLE001 — показываем понятную подсказку новичку
            raise RuntimeError(
                "Не удалось связаться с локальной моделью.\n"
                f"Проверь, что llama-server запущен по адресу {LLAMA_SERVER_URL}\n"
                "Запуск: запусти start_server.bat в этой папке (в отдельном окне).\n"
                f"Исходная ошибка: {exc}"
            ) from exc

        return {"answer": response.content.strip(), "sources": context_chunks}


if __name__ == "__main__":
    doc_path = Path(__file__).parent / "document.txt"

    print("Инициализация ассистента (загрузка эмбеддингов и построение индекса)...")
    assistant = RAGAssistant(doc_path)

    queries = [
        "Какими языками программирования владеет Иван?",
        "Где работал Иван?",
        "Какой опыт у Ивана?",
    ]

    for query in queries:
        print(f"\n{'=' * 60}")
        print(f"Вопрос: {query}")
        result = assistant.ask(query)
        print(f"\nОтвет: {result['answer']}")
        print(f"\nИсточники (top-{len(result['sources'])}):")
        # Показываем, НА КАКОМ тексте основан ответ. Без этого RAG — чёрный ящик:
        # если ответ неверный, непонятно, виноват поиск или модель.
        for i, source in enumerate(result["sources"], 1):
            preview = " ".join(source["text"].split())[:160]
            print(f"  [{i}] {preview}…")

    print("\nТестирование завершено!")
