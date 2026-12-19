"""
Модуль 4. Метрики сервиса (своими руками).

ЗАЧЕМ МЕТРИКИ:
  «Работает у меня» — не то же самое, что «работает у пользователей». Метрики дают
  числа: сколько запросов, сколько ошибок, сколько длится ответ. По ним ловят
  проблемы ДО жалоб пользователей.

Мы считаем метрики сами и отдаём их в формате Prometheus (простой текстовый формат).
В продакшене обычно берут библиотеку prometheus_client — но принцип тот же.
"""

import threading
import time


class Metrics:
    """Простейший потокобезопасный сборщик метрик."""

    def __init__(self):
        # Замок нужен, потому что FastAPI обрабатывает запросы параллельно.
        self._lock = threading.Lock()
        self.requests_total = 0
        self.errors_total = 0
        self.latency_sum = 0.0   # суммарное время ответов (секунды)
        self.latency_count = 0   # число замеров
        self.start_time = time.time()

    def observe(self, latency: float, error: bool = False):
        """Зафиксировать один запрос: его длительность и факт ошибки."""
        with self._lock:
            self.requests_total += 1
            self.latency_sum += latency
            self.latency_count += 1
            if error:
                self.errors_total += 1

    def snapshot(self) -> dict:
        """Текущие значения (для удобного JSON-эндпоинта)."""
        with self._lock:
            avg = self.latency_sum / self.latency_count if self.latency_count else 0.0
            return {
                "requests_total": self.requests_total,
                "errors_total": self.errors_total,
                "avg_latency_seconds": round(avg, 4),
                "uptime_seconds": round(time.time() - self.start_time, 1),
            }

    def render_prometheus(self) -> str:
        """
        Формат экспозиции Prometheus: строки '# HELP'/'# TYPE' + 'имя значение'.
        Такой текст умеет читать любой сборщик метрик.
        """
        with self._lock:
            avg = self.latency_sum / self.latency_count if self.latency_count else 0.0
            uptime = time.time() - self.start_time
            lines = [
                "# HELP rag_requests_total Всего запросов",
                "# TYPE rag_requests_total counter",
                f"rag_requests_total {self.requests_total}",
                "# HELP rag_errors_total Всего ошибок",
                "# TYPE rag_errors_total counter",
                f"rag_errors_total {self.errors_total}",
                "# HELP rag_latency_seconds_sum Суммарное время ответов",
                "# TYPE rag_latency_seconds_sum counter",
                f"rag_latency_seconds_sum {self.latency_sum:.4f}",
                "# HELP rag_latency_seconds_count Число замеров времени",
                "# TYPE rag_latency_seconds_count counter",
                f"rag_latency_seconds_count {self.latency_count}",
                "# HELP rag_latency_seconds_avg Среднее время ответа",
                "# TYPE rag_latency_seconds_avg gauge",
                f"rag_latency_seconds_avg {avg:.4f}",
                "# HELP rag_uptime_seconds Время работы сервиса",
                "# TYPE rag_uptime_seconds gauge",
                f"rag_uptime_seconds {uptime:.1f}",
            ]
        return "\n".join(lines) + "\n"
