import json
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


class CustomE5Embeddings(HuggingFaceEmbeddings):
    """Кастомный класс для поддержки префиксов E5 моделей"""
    
    def __init__(self, model_name, model_kwargs=None, encode_kwargs=None):
        super().__init__(
            model_name=model_name,
            model_kwargs=model_kwargs or {},
            encode_kwargs=encode_kwargs or {}
        )
    
    def embed_query(self, text: str):
        return super().embed_query(f"query: {text}")
    
    def embed_documents(self, texts: list[str]):
        return super().embed_documents([f"passage: {text}" for text in texts])


class RAGAssistant:
    """RAG-ассистент с поддержкой разных LLM"""
    
    def __init__(
        self,
        document_path: str,
        model_config: Dict[str, Any],
        config_model: str,
        embedding_model_name: str = "intfloat/multilingual-e5-small",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        self.config_model = config_model
        self.model_config = model_config
        self.model_name = model_config["name"]
        self.model_type = model_config["type"]
        # Инициализируем эмбеддинги
        self._init_embeddings(embedding_model_name)
        # Загружаем документы
        self._load_documents(document_path, chunk_size, chunk_overlap)
        # Создаём гибридный поиск
        self._init_retrievers()
        # Инициализируем LLM
        self._init_local_llm()
        # Логирование
        self.log_file = Path(__file__).parent / "logs" / "requests.log"
        self.log_file.parent.mkdir(exist_ok=True)
        self.total_cost = 0.0
    
    def _init_embeddings(self, model_name):
        self.embedding_model = CustomE5Embeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
    
    def _load_documents(self, path, chunk_size, chunk_overlap):
        loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
        )
        self.chunks = splitter.split_documents(docs)
        self.chunk_texts = [c.page_content for c in self.chunks]
        self.docs = [Document(page_content=text) for text in self.chunk_texts]
    
    def _init_retrievers(self):
        # BM25 ретривер
        self.bm25_retriever = BM25Retriever.from_documents(self.docs)
        self.bm25_retriever.k = 4
        # Векторный ретривер
        self.vectorstore = FAISS.from_documents(self.docs, self.embedding_model)
        self.vector_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
        # Ensemble Retriever
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[0.5, 0.5]
        )
    
    def _init_local_llm(self):
        """Инициализация локальной модели """
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            cache_dir=Path(__file__).parent.parent.joinpath('models')
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            dtype=torch.float32,
            device_map="cpu",
            cache_dir=Path(__file__).parent.parent.joinpath('models')
        )
    
    def _log_request(self, query: str, answer: str, cost: float, tokens: Dict):
        """Логирование запроса"""
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "model": self.model_name,
            "query": query,
            "answer": answer[:500],  # Обрезаем для краткости
            "cost": cost,
            "tokens": tokens,
            "total_cost": self.total_cost + cost
        }
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    
    def search(self, query: str, k: int = 3) -> List[Dict]:
        """Гибридный поиск релевантных чанков"""
        docs = self.ensemble_retriever.invoke(query)
        return [{"text": doc.page_content} for doc in docs]
    
    def ask(
        self,
        query: str,
        k: int = 5,
        override_params: Optional[Dict] = None,
    ) -> Dict:
        """
        Ответ на вопрос с использованием RAG
        
        Args:
            query: вопрос пользователя
            k: количество чанков для контекста
            override_params: параметры генерации для переопределения
        
        Returns:
            dict: ответ, источники, стоимость
        """
        # Поиск
        context_chunks = self.search(query, k)
        if not context_chunks:
            return {
                "answer": "Не удалось найти релевантную информацию.",
                "sources": [],
                "cost": 0.0,
                "tokens": {}
            }
        context = "\n\n".join([chunk['text'] for chunk in context_chunks])
        # Формирование промпта
        messages = [
            {
                "role": "system",
                "content": "Ты — ассистент, который отвечает на вопросы строго на основе предоставленного контекста. Если в контексте нет ответа, скажи 'Недостаточно информации'."
            },
            {
                "role": "user",
                "content": f"Контекст:\n{context}\n\nВопрос: {query}\n\nОтвет:"
            }
        ]
        # Генерация
        answer, tokens, cost = self._generate_local(messages, override_params)
        # Логирование
        self.total_cost += cost
        self._log_request(query, answer, cost, tokens)
        return {
            "answer": answer,
            "sources": context_chunks,
            "cost": cost,
            "tokens": tokens,
            "total_cost": self.total_cost
        }
    
    def _generate_local(self, messages: List[Dict], override_params: Optional[Dict] = None) -> tuple:
        """Генерация локальной моделью"""
        # Применяем chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt")
        # Параметры генерации
        params = {
            "max_new_tokens": 256,
            "temperature": 0.1,
            "do_sample": True,
            "top_p": 0.8,
            "pad_token_id": self.tokenizer.eos_token_id
        }
        if override_params:
            params.update(override_params)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **params)
        response = self.tokenizer.decode(
            outputs[0][len(inputs.input_ids[0]):],
            skip_special_tokens=True
        )
        # Для локальной модели стоимость = 0
        tokens = {"input": len(inputs.input_ids[0]), "output": len(outputs[0]) - len(inputs.input_ids[0])}
        return response.strip(), tokens, 0.0


def create_assistant_from_config(
    document_path: str,
    model_name: str = "qwen_local",
    config_path: str = "config.yaml"
) -> RAGAssistant:
    """Создание ассистента из конфига"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    model_config = config["models"][model_name]
    return RAGAssistant(document_path, model_config, model_name)