# Docker-образ для сервиса (ОПЦИОНАЛЬНО).
#
# ВНИМАНИЕ: Docker на слабой машине сам ест память и диск. Этот модуль можно пройти
# и без Docker — просто запусти uvicorn напрямую (см. start.bat). Docker здесь нужен,
# чтобы ПОКАЗАТЬ идею упаковки сервиса в контейнер.

FROM python:3.11-slim

WORKDIR /app

# Сначала зависимости — так Docker кэширует их и не переустанавливает при каждой правке кода.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Затем код.
COPY . .

# Порт сервиса.
EXPOSE 8000

# Кэш Hugging Face (эмбеддинги). В docker-compose.yml он подключён как том,
# чтобы модель не скачивалась заново при каждом пересоздании контейнера.
ENV HF_HOME=/app/hf_cache

# Модель (llama-server) живёт ВНЕ контейнера — на хосте. Адрес передаём через окружение.
ENV LLAMA_SERVER_URL=http://host.docker.internal:8080/v1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
