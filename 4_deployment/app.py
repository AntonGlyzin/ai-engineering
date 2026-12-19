"""
Модуль 4. Сервис с API и метриками (FastAPI).

ЧТО ДЕЛАЕТ:
  - /ask     — вопрос → ответ (RAG + локальная модель)
  - /health  — «жив ли сервис» (для проверок и оркестраторов)
  - /metrics — метрики в формате Prometheus
  - /stats   — те же метрики в JSON (удобно смотреть глазами)

Почему это «деплой»: код превращается в СЕРВИС, к которому ходят по сети, и у
которого есть наблюдаемость (health + metrics). Модель живёт отдельно (llama-server).

Запуск:
  uvicorn app:app --host 127.0.0.1 --port 8000
"""

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from monitoring import Metrics
from rag import RAG

app = FastAPI(title="RAG Service", version="1.0")
metrics = Metrics()

# Создаём RAG-ядро один раз при старте (эмбеддинги + индекс — дорого).
rag = RAG(Path(__file__).parent / "document.txt")


class QueryRequest(BaseModel):
    query: str
    k: int = 3


class QueryResponse(BaseModel):
    answer: str
    sources: list


@app.middleware("http")
async def measure_latency(request, call_next):
    """
    Middleware — «обёртка» вокруг каждого запроса.

    ЗАЧЕМ: мы хотим измерять ВРЕМЯ и ОШИБКИ для всех эндпоинтов одинаково,
    не повторяя код в каждом. Это типовой приём в веб-сервисах.
    """
    start = time.perf_counter()
    try:
        response = await call_next(request)
        elapsed = time.perf_counter() - start
        metrics.observe(elapsed, error=response.status_code >= 500)
        return response
    except Exception:
        metrics.observe(time.perf_counter() - start, error=True)
        raise


@app.get("/health")
async def health():
    """Liveness: сервис жив. Оркестраторы (Docker/K8s) дергают этот эндпоинт."""
    return {"status": "ok"}


@app.get("/stats")
async def stats():
    """Метрики в JSON — удобно глянуть в браузере."""
    return metrics.snapshot()


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    """Метрики в формате Prometheus — их собирает система мониторинга."""
    return metrics.render_prometheus()


@app.post("/ask", response_model=QueryResponse)
async def ask(request: QueryRequest):
    try:
        result = rag.ask(request.query, k=request.k)
    except Exception as exc:  # noqa: BLE001
        # Отдаём 503, если не смогли достучаться до модели — это «сервис недоступен».
        raise HTTPException(status_code=503, detail=f"Модель недоступна: {exc}") from exc
    return QueryResponse(**result)
