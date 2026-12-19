"""
Модуль 1. Веб-API над локальным RAG-ассистентом (FastAPI).

ИДЕЯ: обернуть ассистента в HTTP-сервис. Так его можно открыть в браузере,
дёрнуть из другого скрипта или показать другу. Модель всё так же считает
llama-server на GPU — FastAPI лишь принимает запросы и возвращает ответы.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

# Кэш моделей HuggingFace (эмбеддинги) кладём рядом с репозиторием,
# чтобы не засорять системный диск. Делаем это ДО импорта rag_assistant.
CACHE_DIR = Path(__file__).parent.parent / "models"
CACHE_DIR.mkdir(exist_ok=True)
os.environ.setdefault("HF_HOME", str(CACHE_DIR))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(CACHE_DIR))

from rag_assistant import create_assistant_from_config  # noqa: E402

config_path = Path(__file__).parent / "config.yaml"
document_path = Path(__file__).parent / "document.txt"

# Имя профиля по умолчанию (должно быть в config.yaml).
DEFAULT_MODEL = "qwen3b"

app = FastAPI(title="RAG Assistant API", version="1.0")

# Отдаём статику (веб-страница чата).
app.mount(
    "/static",
    StaticFiles(directory=str(Path(__file__).parent / "static")),
    name="static",
)

# Кэш ассистентов по имени профиля.
# ЗАЧЕМ: создание ассистента (загрузка эмбеддингов + построение индекса) — дорого.
# Держим готовые объекты в памяти и переиспользуем между запросами.
_assistants: Dict[str, Any] = {}


def get_assistant(model_name: str):
    """Вернуть (создать при первом обращении) ассистента для профиля."""
    if model_name not in _assistants:
        _assistants[model_name] = create_assistant_from_config(
            document_path=str(document_path),
            model_name=model_name,
            config_path=str(config_path),
        )
    return _assistants[model_name]


# Создаём ассистента по умолчанию при старте сервера.
# ВАЖНО: это НЕ подключение к модели — ChatOpenAI соединяется лениво, при первом
# запросе. Поэтому сервер поднимется, даже если llama-server ещё не запущен.
try:
    assistant = get_assistant(DEFAULT_MODEL)
    print(f"Ассистент готов (профиль: {DEFAULT_MODEL})")
except Exception as e:  # noqa: BLE001
    print(f"Ошибка инициализации: {e}")
    assistant = None


# ---------- Схемы запроса/ответа ----------

class QueryRequest(BaseModel):
    query: str
    k: int = 4
    model: Optional[str] = None
    params: Optional[Dict[str, Any]] = None


class QueryResponse(BaseModel):
    answer: str
    sources: list
    cost: float
    tokens: dict
    total_cost: float
    model: str


# ---------- Эндпоинты ----------

@app.get("/", response_class=HTMLResponse)
async def root():
    """Отдаём страницу чата."""
    html = Path(__file__).parent / "static" / "index.html"
    return html.read_text(encoding="utf-8")


@app.get("/health")
async def health():
    """Проверка живости сервиса."""
    return {"status": "ok", "assistant_ready": assistant is not None}


@app.post("/ask", response_model=QueryResponse)
def ask(request: QueryRequest):
    """
    Обработка вопроса: поиск по документу + генерация локальной моделью.

    Это обычная (синхронная) функция, а не `async def`: внутри вызывается
    блокирующий HTTP-запрос к llama-server. FastAPI выполнит её в пуле
    потоков, поэтому /health и другие запросы не будут ждать генерацию.
    """
    model_name = request.model or DEFAULT_MODEL

    try:
        asst = get_assistant(model_name)
    except KeyError as e:
        # Профиля нет в конфиге — это ошибка клиента (400), а не сервера (500).
        raise HTTPException(status_code=400, detail=str(e)) from e

    try:
        result = asst.ask(request.query, k=request.k, override_params=request.params)
    except Exception as e:  # noqa: BLE001
        # Модель не запущена / профиль недоступен — отдаём 503 и понятный текст,
        # а не голый 500. Веб-чат покажет detail пользователю.
        raise HTTPException(status_code=503, detail=str(e)) from e
    result["model"] = model_name
    return QueryResponse(**result)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
