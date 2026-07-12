from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline, GenerationConfig
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from rank_bm25 import BM25Okapi
import jieba


class RAGAssistant:
    
    def __init__(self, document_path, model_name="intfloat/multilingual-e5-small"):
        self.embedding_model = SentenceTransformer(model_name, device="cpu")
        self.chunks = []
        self.index = None
        
        # Загружаем и обрабатываем документ
        self._load_document(document_path)
        self._build_index()
        self._build_bm25_index()
        # Загружаем Qwen
        self.tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen1.5-1.8B-Chat",  # Используйте Chat версию!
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

    def _build_bm25_index(self):
        # Токенизируем чанки (для русского текста)
        tokenized_chunks = [jieba.lcut(text) for text in self.chunk_texts]
        self.bm25 = BM25Okapi(tokenized_chunks)
    
    def _load_document(self, path):
        loader = TextLoader(path, encoding="utf-8")
        docs = loader.load()
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", " ", ""],
        )
        self.chunks = splitter.split_documents(docs)
        self.chunk_texts = [c.page_content for c in self.chunks]
        
    def _build_index(self):
        # Для multilingual-e5 моделей нужен префикс
        if "multilingual-e5" in str(self.embedding_model.tokenizer):
            # Добавляем префикс для поисковых запросов
            texts_to_embed = [f"passage: {text}" for text in self.chunk_texts]
        else:
            texts_to_embed = self.chunk_texts
        embeddings = self.embedding_model.encode(
            texts_to_embed, 
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True 
        )
        dimension = embeddings.shape[1]
        # Нормализуем векторы для косинусного сходства
        faiss.normalize_L2(embeddings)
        # Используем Inner Product (эквивалент косинусного сходства после нормализации)
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings.astype(np.float32))
        
    def search(self, query, k=3, alpha=0.4):
        # Для multilingual-e5 нужен префикс "query: "
        if "multilingual-e5" in str(self.embedding_model.tokenizer):
            query_text = f"query: {query}"
        else:
            query_text = query
        query_embedding = self.embedding_model.encode(
            [query_text], 
            convert_to_numpy=True
        )
        distances, indices = self.index.search(
            query_embedding.astype(np.float32), 
            k*2
        )
        semantic_scores = {}
        for i, idx in enumerate(indices[0]):
            # Нормализуем расстояние (Inner Product = косинусное сходство)
            semantic_scores[idx] = distances[0][i]  # Для IndexFlatIP чем больше, тем лучше

        # Ключевой поиск (BM25)
        query_tokens = jieba.lcut(query)
        bm25_scores = self.bm25.get_scores(query_tokens)
        max_bm25 = max(bm25_scores) if len(bm25_scores) else 1
        bm25_scores_dict = {idx: score/max_bm25 for idx, score in enumerate(bm25_scores)}

        # Гибридный поиск
        combined_scores = {}
        all_indices = set(semantic_scores.keys()) | set(bm25_scores_dict.keys())
        for idx in all_indices:
            # Нормализуем семантический скор (приводим к [0, 1])
            sem_score = semantic_scores.get(idx, 0)
            # Для IndexFlatIP скор может быть >1, нормализуем
            sem_score_norm = 1 / (1 + np.exp(-sem_score))  # Сигмоида
            s = sem_score_norm * alpha + bm25_scores_dict.get(idx, 0) * (1 - alpha)
            combined_scores[idx] = s

        sorted_indices = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in sorted_indices[:k]:
            results.append({
                "text": self.chunk_texts[idx],
                "score": score,
                "index": idx
            })
        return results
    
    def ask(self, query, k=3):
        context_chunks = self.search(query, k)
        context = "\n\n".join([r['text'] for r in context_chunks])
        
        # Правильный формат для Qwen-Chat
        messages = [
            {"role": "system", "content": f"""
            Ты — ассистент, который отвечает на вопросы строго на основе предоставленного контекста. 
            Запрещено использовать свои знания. 
            Запрещено добавлять информацию, которой нет в контексте. 
            Если в контексте нет точного ответа, скажи: 'В контексте нет информации об этом.' 
            Контекст: \
            \n{context}
             """},
            {"role": "user", "content": query}
        ]
        
        # Форматируем в стиле Qwen
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer([text], return_tensors="pt")
        
        # Генерируем ответ
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.0,
                do_sample=False
            )
        
        # Извлекаем только ответ (без промпта)
        response = self.tokenizer.decode(
            outputs[0][len(inputs.input_ids[0]):],
            skip_special_tokens=True
        )
        
        return {
            "answer": response.strip(),
            "sources": context_chunks
        }

# Использование
if __name__ == "__main__":
    # Создайте файл document.txt с каким-нибудь текстом
    assistant = RAGAssistant(Path(__file__).parent.joinpath("document.txt" ))
    
    while True:
        query = input("\nВаш вопрос (или 'exit' для выхода): ")
        if query.lower() == 'exit':
            break
        
        result = assistant.ask(query)
        print("\n=== Ответ ===")
        print(result['answer'])