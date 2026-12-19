"""
Финальный проект. Агентный RAG-ассистент по нескольким документам.

ЗДЕСЬ СОБИРАЕТСЯ ВСЁ ВМЕСТЕ:
  - модуль 0: RAG (загрузка → чанки → эмбеддинги → поиск → генерация);
  - модуль 2: гибридный поиск (BM25 + вектор);
  - модуль 3: агент с инструментами (поиск по документам + калькулятор);
  - модуль 4: сервис с API и метриками (см. app.py).

Отличие от модуля 3: база знаний состоит из НЕСКОЛЬКИХ файлов, и инструмент поиска
возвращает источник каждого фрагмента.
"""

import ast
import operator
import os
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openai import ChatOpenAI

import warnings
warnings.filterwarnings("ignore")


LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1")
LLM_MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "qwen2.5-3b-instruct")

SYSTEM_PROMPT = (
    "Ты — ассистент компании «ЛокальТех». Отвечай строго на основе найденных "
    "документов. Используй инструменты, чтобы получить факты. Отвечай кратко и по делу. "
    "Если ответа нет в документах — скажи 'Недостаточно информации'."
)


# ---------- Безопасный калькулятор (как в модуле 3) ----------

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expression: str) -> float:
    """Арифметика через ast — без опасного eval()."""
    tree = ast.parse(expression, mode="eval").body

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Недопустимое выражение: {expression}")

    return _eval(tree)


class FinalAssistant:
    """RAG по папке документов + агент с инструментами."""

    class _E5(HuggingFaceEmbeddings):
        def embed_query(self, text):
            return super().embed_query(f"query: {text}")

        def embed_documents(self, texts):
            return super().embed_documents([f"passage: {t}" for t in texts])

    def __init__(self, docs_dir: str):
        self._load_documents(docs_dir)
        self._init_retriever()
        self._init_tools()
        self._init_llm()

    # ---------- Индексация ----------

    def _load_documents(self, docs_dir):
        loader = DirectoryLoader(
            str(docs_dir), glob="**/*.md",
            loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"},
        )
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=400, chunk_overlap=80,
            separators=["\n## ", "\n\n", "\n", ". ", " "],
        )
        # Сохраняем metadata (путь к файлу) — чтобы показывать источник.
        self.chunks = [
            Document(page_content=c.page_content, metadata=c.metadata)
            for c in splitter.split_documents(docs)
        ]

    def _init_retriever(self):
        bm25 = BM25Retriever.from_documents(self.chunks)
        bm25.k = 6
        vec = FAISS.from_documents(
            self.chunks,
            self._E5(
                model_name="intfloat/multilingual-e5-small",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            ),
        ).as_retriever(search_kwargs={"k": 6})
        self.retriever = EnsembleRetriever(retrievers=[bm25, vec], weights=[0.5, 0.5])

    def search(self, query: str, k: int = 6):
        """
        Публичный поиск — используется и инструментом, и оценкой.

        k=6 (а не 4): на нашем golden set при k=4 вопрос «Сколько стоит тариф
        Business?» промахивался — нужный чанк pricing.md оказывался на 6-м месте.
        Это честный пример того, что «больше контекста» иногда спасает ответ.
        """
        docs = self.retriever.invoke(query)[:k]
        return [{"text": d.page_content, "source": Path(d.metadata.get("source", "")).name}
                for d in docs]

    # ---------- Инструменты ----------

    def _init_tools(self):
        retriever_search = self.search

        @tool
        def search_documents(query: str) -> str:
            """Ищет информацию в базе документов компании «ЛокальТех».
            Используй для вопросов про тарифы, гарантию, возврат, требования к железу."""
            results = retriever_search(query, k=6)
            if not results:
                return "Ничего не найдено."
            return "\n\n".join(f"[{r['source']}] {r['text']}" for r in results)

        @tool
        def calculator(expression: str) -> str:
            """Вычисляет арифметическое выражение, например '1500 * 12'."""
            return str(safe_eval(expression))

        self.tools = [search_documents, calculator]
        self.tools_by_name = {t.name: t for t in self.tools}

    def _init_llm(self):
        llm = ChatOpenAI(
            base_url=LLAMA_SERVER_URL,
            api_key="sk-no-key-required",
            model=LLM_MODEL_NAME,
            temperature=0.1,
        )
        self.llm_with_tools = llm.bind_tools(self.tools)

    # ---------- Агент ----------

    def ask(self, question: str, max_steps: int = 6) -> dict:
        """Полный цикл агента. Возвращает ответ и список выполненных шагов."""
        messages = [("system", SYSTEM_PROMPT), ("human", question)]
        steps = []

        for _ in range(max_steps):
            ai = self.llm_with_tools.invoke(messages)
            messages.append(ai)

            if not ai.tool_calls:
                return {"answer": ai.content.strip(), "steps": steps}

            for call in ai.tool_calls:
                tool_obj = self.tools_by_name.get(call["name"])
                result = tool_obj.invoke(call["args"]) if tool_obj else f"Нет инструмента {call['name']}"
                steps.append({"tool": call["name"], "args": call["args"]})
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

        return {"answer": "Не удалось завершить за отведённые шаги.", "steps": steps}


if __name__ == "__main__":
    docs = Path(__file__).parent / "documents"
    print("Инициализация финального ассистента...")
    assistant = FinalAssistant(str(docs))

    questions = [
        "Сколько стоит тариф Business?",
        "Какая скидка при оплате за год?",
        "Сколько будет 5000 * 12 со скидкой 15%?",  # потребует и поиск, и калькулятор
    ]
    for q in questions:
        print(f"\n{'=' * 60}\nВопрос: {q}")
        result = assistant.ask(q)
        print(f"Ответ: {result['answer']}")
        if result["steps"]:
            print("Шаги:", ", ".join(f"{s['tool']}({s['args']})" for s in result["steps"]))
