"""
Модуль 4. Сервис с API и метриками (FastAPI).

ЧТО ДЕЛАЕТ:
  - /ask     — вопрос → ответ (RAG + локальная модель)
  - /health  — «жив ли сервис» (liveness, отвечает даже без модели)
  - /ready   — «готов ли сервис отвечать» (проверяет доступность llama-server)
  - /metrics — метрики в формате Prometheus
  - /stats   — те же метрики в JSON (удобно смотреть глазами)

Почему это «деплой»: код превращается в СЕРВИС, к которому ходят по сети, и у
которого есть наблюдаемость (health + metrics). Модель живёт отдельно (llama-server).

Запуск:
  uvicorn app:app --host 127.0.0.1 --port 8000
"""

import time
import urllib.error
import urllib.request
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from monitoring import Metrics
from rag import LLAMA_SERVER_URL, RAG

app = FastAPI(title="RAG Service", version="1.0")
metrics = Metrics()

# Создаём RAG-ядро один раз при старте (эмбеддинги + индекс — дорого).
rag = RAG(Path(__file__).parent / "document.txt")

# Служебные эндпоинты, которые не являются работой приложения и не должны
# раздувать requests_total. Просмотр /stats или опрос /health — не запрос
# пользователя к ассистенту.
MONITORING_PATHS = {"/health", "/ready", "/stats", "/metrics", "/docs", "/redoc", "/openapi.json"}
LLAMA_HEALTH_URL = LLAMA_SERVER_URL.rsplit("/v1", 1)[0] + "/health"


def model_is_available(timeout: float = 1.5) -> bool:
    """Проверить, отвечает ли llama-server. Используется только в /ready."""
    try:
        with urllib.request.urlopen(LLAMA_HEALTH_URL, timeout=timeout) as response:
            return 200 <= response.status < 300
    except Exception:  # noqa: BLE001 — недоступность модели это нормальная ситуация
        return False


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

    Служебные /health, /ready, /stats, /metrics пропускаем: иначе они сами
    увеличивают requests_total и портят статистику приложения.
    """
    if request.url.path in MONITORING_PATHS:
        return await call_next(request)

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


@app.get("/ready")
def ready():
    """
    Readiness: сервис не просто жив, а готов отвечать — модель доступна.

    /health остаётся честным liveness-эндпоинтом: он отвечает 200 даже при
    остановленном llama-server. Если нужна проверка «можно ли спрашивать» —
    используй /ready (или смотри /ask → 503).
    """
    if not model_is_available():
        raise HTTPException(
            status_code=503,
            detail=f"Модель недоступна: {LLAMA_HEALTH_URL}",
        )
    return {"status": "ready", "model_url": LLAMA_SERVER_URL}


@app.get("/stats")
async def stats():
    """Метрики в JSON — удобно глянуть в браузере."""
    return metrics.snapshot()


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    """Метрики в формате Prometheus — их собирает система мониторинга."""
    return metrics.render_prometheus()


@app.post("/ask", response_model=QueryResponse)
def ask(request: QueryRequest):
    """
    Вопрос ассистенту. Обычная (синхронная) функция: внутри — блокирующий
    вызов llama-server. FastAPI выполнит её в рабочем потоке, поэтому
    /health и /stats остаются отзывчивыми, пока модель генерирует ответ.
    """
    try:
        result = rag.ask(request.query, k=request.k)
    except Exception as exc:  # noqa: BLE001
        # Отдаём 503, если не смогли достучаться до модели — это «сервис недоступен».
        raise HTTPException(status_code=503, detail=f"Модель недоступна: {exc}") from exc
    return QueryResponse(**result)
