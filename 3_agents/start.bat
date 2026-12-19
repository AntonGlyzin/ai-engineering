@echo off
REM ============================================================
REM  Модуль 3: агент с инструментами (function calling).
REM
REM  Сначала подними модель (в отдельном окне):
REM      ..\0_basic_rag\start_server.bat
REM
REM  Затем запусти агента:
REM      python agent.py
REM ============================================================

..\env\Scripts\python.exe agent.py

pause
