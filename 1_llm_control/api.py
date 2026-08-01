import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any
from pathlib import Path
import uvicorn

# Настройка кэширования
CACHE_DIR = Path(__file__).parent / "hf_cache"
CACHE_DIR.mkdir(exist_ok=True)
os.environ["HF_HOME"] = str(CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(CACHE_DIR)
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(CACHE_DIR)

from rag_assistant import create_assistant_from_config

config_path = Path(__file__).parent / "config.yaml"


# Инициализация приложения
app = FastAPI(title="RAG Assistant API", version="1.0")

# Статика
app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")

# Создаём ассистента
try:
    assistant = create_assistant_from_config(
        document_path=Path(__file__).parent / "document.txt",
        model_name="qwen_local", 
        config_path=config_path
    )
    print("✅ Ассистент готов")
except Exception as e:
    print(f"❌ Ошибка инициализации: {e}")
    assistant = None


# Модели данных
class QueryRequest(BaseModel):
    query: str
    k: int = 3
    model: Optional[str] = None
    params: Optional[Dict[str, Any]] = None


class QueryResponse(BaseModel):
    answer: str
    sources: list
    cost: float
    tokens: dict
    total_cost: float
    model: str


@app.get("/", response_class=HTMLResponse)
async def root():
    """Главная страница"""
    with open(str(Path(__file__).parent / 'static' / "index.html"), "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
async def health():
    """Проверка здоровья сервиса"""
    return {"status": "ok", "assistant_ready": assistant is not None}


@app.post("/ask", response_model=QueryResponse)
async def ask(request: QueryRequest):
    """Обработка вопроса"""
    if assistant is None:
        raise HTTPException(status_code=503, detail="Ассистент не инициализирован")
    # Используем модель из запроса, если передана
    if request.model and request.model != assistant.config_model:
        # Пересоздаём ассистент с другой моделью
        new_assistant = create_assistant_from_config(
            document_path=Path(__file__).parent / "document.txt",
            model_name=request.model,
            config_path=config_path
        )
        result = new_assistant.ask(request.query, request.k, request.params)
        result["model"] = request.model
        return QueryResponse(**result)
    # Используем ассистент по умолчанию
    result = assistant.ask(request.query, request.k, request.params)
    result["model"] = assistant.model_name
    return QueryResponse(**result)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)