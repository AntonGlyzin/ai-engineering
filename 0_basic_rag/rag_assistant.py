from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from langchain_classic.retrievers import EnsembleRetriever, BM25Retriever
from langchain_classic.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_classic.embeddings import HuggingFaceEmbeddings
import warnings
warnings.filterwarnings('ignore')


class CustomE5Embeddings(HuggingFaceEmbeddings):
    """Кастомный класс для поддержки префиксов E5 моделей"""
    
    def __init__(self, model_name, model_kwargs=None, encode_kwargs=None):
        super().__init__(
            model_name=model_name,
            model_kwargs=model_kwargs or {},
            encode_kwargs=encode_kwargs or {}
        )
    
    def embed_query(self, text: str):
        """Добавляет префикс 'query: ' для поисковых запросов"""
        return super().embed_query(f"query: {text}")
    
    def embed_documents(self, texts: list[str]):
        """Добавляет префикс 'passage: ' для документов"""
        return super().embed_documents([f"passage: {text}" for text in texts])


class RAGAssistant:
    
    def __init__(self, document_path):
        # Загружаем Qwen
        self.tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen1.5-1.8B-Chat",
            trust_remote_code=True,
            cache_dir=Path(__file__).parent.parent.joinpath('models')
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen1.5-1.8B-Chat",
            trust_remote_code=True,
            dtype=torch.float32,
            device_map="cpu",
            cache_dir=Path(__file__).parent.parent.joinpath('models')
        )
        # Создаем обертку для эмбеддинг-модели
        self.embedding_model = CustomE5Embeddings(
            model_name="intfloat/multilingual-e5-small",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        
        # Загружаем и обрабатываем документ
        loader = TextLoader(document_path, encoding="utf-8")
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", " ", ""],
        )
        self.chunks = splitter.split_documents(docs)
        self.chunk_texts = [c.page_content for c in self.chunks]
        
        # Преобразуем чанки в формат Document для LangChain
        docs = [Document(page_content=text) for text in self.chunk_texts]
        
        # Создаем BM25 ретривер (ключевой поиск)
        self.bm25_retriever = BM25Retriever.from_documents(docs)
        self.bm25_retriever.k = 4
        
        # Создаем векторное хранилище FAISS
        self.vectorstore = FAISS.from_documents(docs, self.embedding_model)
        self.vector_retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
        
        # Создаем EnsembleRetriever (гибридный поиск)
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[0.5, 0.5]  # Веса для BM25 и векторного поиска
        )
    
    def search(self, query, k=3):
        """
        Поиск релевантных чанков
        
        Args:
            query: поисковый запрос
            k: количество результатов
        
        Returns:
            list: список найденных чанков с метаданными
        """
        docs = self.ensemble_retriever.invoke(query)
        
        # Ограничиваем количество результатов
        docs = docs[:k]
        
        results = []
        for doc in docs:
            results.append({
                "text": doc.page_content,
                "metadata": doc.metadata if hasattr(doc, 'metadata') else {}
            })
        
        return results
    
    def ask(self, query, k=3):
        """
        Ответ на вопрос с использованием RAG
        
        Args:
            query: вопрос
            k: количество чанков для контекста
            method: метод поиска
        
        Returns:
            dict: ответ и источники
        """
        # Ищем релевантные чанки
        context_chunks = self.search(query, k=k)
        
        if not context_chunks:
            return {
                "answer": "Не удалось найти релевантную информацию.",
                "sources": []
            }
        
        # Формируем контекст
        context = "\n\n".join([chunk['text'] for chunk in context_chunks])
        
        # Формируем промпт для Qwen
        messages = [
            {
                "role": "system",
                "content": "Ты — ассистент, который отвечает на вопросы строго на основе предоставленного контекста. "
                          "Если в контексте нет ответа, скажи 'Недостаточно информации'."
            },
            {
                "role": "user",
                "content": f"Контекст:\n{context}\n\nВопрос: {query}\n\nОтвет:"
            }
        ]
        
        # Применяем chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Токенизируем
        inputs = self.tokenizer([text], return_tensors="pt")
        
        # Генерируем ответ
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.1,
                do_sample=False,
                top_p=0.8,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Декодируем ответ
        response = self.tokenizer.decode(
            outputs[0][len(inputs.input_ids[0]):],
            skip_special_tokens=True
        )
        
        return {
            "answer": response.strip(),
            "sources": context_chunks
        }


if __name__ == "__main__":
    # Создаем тестовый документ если его нет
    doc_path = Path(__file__).parent.joinpath("document.txt")
    
    # Инициализация
    assistant = RAGAssistant(doc_path)
    
    # Тестовые запросы
    queries = [
        "Какими языками программирования владеет Иван?",
        "Где работал Иван?",
        "Какой опыт у Ивана?",
    ]
    
    for query in queries:
        print(f"\n{'='*60}")
        # Получаем ответ
        result = assistant.ask(query)
        print(f"\nОтвет: {result['answer']}")
    
    print("\nТестирование завершено!")