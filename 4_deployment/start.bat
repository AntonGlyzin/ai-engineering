@echo off
REM ============================================================
REM  Модуль 4: сервис с API и метриками.
REM
REM  Сначала подними модель (в отдельном окне):
REM      ..\0_basic_rag\start_server.bat
REM
REM  Затем запусти сервис:
REM      python -m uvicorn app:app --host 127.0.0.1 --port 8000
REM
REM  Проверь в браузере:
REM      http://127.0.0.1:8000/health
REM      http://127.0.0.1:8000/stats
REM      http://127.0.0.1:8000/metrics
REM      http://127.0.0.1:8000/docs   (интерактивная документация API)
REM ============================================================

..\env\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000

pause
