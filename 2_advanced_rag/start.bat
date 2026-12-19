@echo off
REM ============================================================
REM  Модуль 2: продвинутый RAG (гибридный поиск + реранкинг).
REM
REM  Сначала подними модель (в отдельном окне):
REM      ..\0_basic_rag\start_server.bat
REM
REM  Затем можно:
REM      python evaluate.py     — сравнить качество до/после реранкинга
REM      python rag_assistant.py — задать вопросы в консоли
REM ============================================================

..\env\Scripts\python.exe evaluate.py

pause
