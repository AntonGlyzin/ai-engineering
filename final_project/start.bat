@echo off
REM ============================================================
REM  Финальный проект: агентный RAG-сервис.
REM
REM  Сначала подними модель (в отдельном окне):
REM      ..\start_server.ps1
REM
REM  Затем запусти сервис:
REM      python -m uvicorn app:app --host 127.0.0.1 --port 8000
REM
REM  Или оцени качество поиска:
REM      python evaluate.py
REM ============================================================

..\env\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000

pause
