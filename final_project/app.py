"""
Финальный проект. Сервис с API и метриками (FastAPI).

Объединяет:
  - агентный RAG-ассистент (assistant.py);
  - эндпоинты /ask, /health, /metrics, /stats (как в модуле 4).

Запуск:
  uvicorn app:app --host 127.0.0.1 --port 8000
"""

import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from assistant import FinalAssistant


# ---------- Простые метрики (как в модуле 4) ----------

class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.requests_total = 0
        self.errors_total = 0
        self.latency_sum = 0.0
        self.latency_count = 0
        self.start_time = time.time()

    def observe(self, latency, error=False):
        with self._lock:
            self.requests_total += 1
            self.latency_sum += latency
            self.latency_count += 1
            if error:
                self.errors_total += 1

    def snapshot(self):
        with self._lock:
            avg = self.latency_sum / self.latency_count if self.latency_count else 0.0
            return {
                "requests_total": self.requests_total,
                "errors_total": self.errors_total,
                "avg_latency_seconds": round(avg, 4),
                "uptime_seconds": round(time.time() - self.start_time, 1),
            }

    def render_prometheus(self):
        with self._lock:
            avg = self.latency_sum / self.latency_count if self.latency_count else 0.0
            uptime = time.time() - self.start_time
            return "\n".join([
                "# HELP rag_requests_total Всего запросов",
                "# TYPE rag_requests_total counter",
                f"rag_requests_total {self.requests_total}",
                "# HELP rag_errors_total Всего ошибок",
                "# TYPE rag_errors_total counter",
                f"rag_errors_total {self.errors_total}",
                "# HELP rag_latency_seconds_avg Среднее время ответа",
                "# TYPE rag_latency_seconds_avg gauge",
                f"rag_latency_seconds_avg {avg:.4f}",
                "# HELP rag_uptime_seconds Время работы",
                "# TYPE rag_uptime_seconds gauge",
                f"rag_uptime_seconds {uptime:.1f}",
            ]) + "\n"


app = FastAPI(title="LokalTech Assistant", version="1.0")
metrics = Metrics()

# Ассистент создаётся один раз при старте (индекс строится долго).
assistant = FinalAssistant(str(Path(__file__).parent / "documents"))


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    steps: list


@app.middleware("http")
async def measure_latency(request, call_next):
    start = time.perf_counter()
    try:
        response = await call_next(request)
        metrics.observe(time.perf_counter() - start, error=response.status_code >= 500)
        return response
    except Exception:
        metrics.observe(time.perf_counter() - start, error=True)
        raise


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/stats")
async def stats():
    return metrics.snapshot()


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    return metrics.render_prometheus()


@app.post("/ask", response_model=QueryResponse)
async def ask(request: QueryRequest):
    try:
        result = assistant.ask(request.query)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Модель недоступна: {exc}") from exc
    return QueryResponse(**result)
