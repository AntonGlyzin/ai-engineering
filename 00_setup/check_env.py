"""
Урок 00. Проверка окружения курса «Локальный AI-инженер».

Ничего не запускает и не меняет: только смотрит, всё ли готово.

Запуск (из корня репозитория):
  .\\env\\Scripts\\python.exe 00_setup\\check_env.py
"""

from __future__ import annotations

import importlib.util
import socket
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON_IN_ENV = ROOT / "env" / "Scripts" / "python.exe"
LLAMA_SERVER = ROOT / "tools" / "llama.cpp" / "llama-server.exe"
MODEL = ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"
LLAMA_URL = "http://127.0.0.1:8080/health"
APP_PORT = 8000

PACKAGES = [
    "langchain",
    "langchain_community",
    "langchain_openai",
    "langchain_text_splitters",
    "langchain_classic",
    "sentence_transformers",
    "faiss",
    "rank_bm25",
    "fastapi",
    "uvicorn",
    "yaml",
    "torch",
]

problems: list[str] = []
warnings: list[str] = []


def line(ok: bool, text: str) -> None:
    print(f"  [{'OK' if ok else '!!'}] {text}")


def section(title: str) -> None:
    print(f"\n{title}")


def can_connect(port: int, timeout: float = 0.7) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def check_python() -> None:
    section("1. Python")
    version = sys.version_info
    ok_version = version >= (3, 10)
    line(ok_version, f"версия: {version.major}.{version.minor}.{version.micro} (нужна 3.10+)")
    if not ok_version:
        problems.append("Python старше 3.10")

    exe = Path(sys.executable).resolve()
    in_env = exe == PYTHON_IN_ENV.resolve() if PYTHON_IN_ENV.exists() else False
    if in_env:
        print(f"  [OK] интерпретатор: {exe}")
    else:
        print(f"  [i] интерпретатор: {exe} (системный; для модулей активируй env)")
        warnings.append(
            "запущен не Python из env. Это не страшно для проверки, но для модулей "
            "активируй env или вызывай .\\env\\Scripts\\python.exe"
        )


def check_packages() -> None:
    section("2. Python-пакеты")
    missing = []
    for name in PACKAGES:
        found = importlib.util.find_spec(name) is not None
        if not found:
            missing.append(name)
        print(f"  [{'OK' if found else '[!!]'}] {name}")
    if missing:
        problems.append(
            "не установлены пакеты: " + ", ".join(missing) + ". Запусти .\\install.ps1 "
            "или .\\env\\Scripts\\python.exe -m pip install -r requirements.txt"
        )


def check_files() -> None:
    section("3. Движок и модель")
    line(LLAMA_SERVER.exists(), f"llama-server: {LLAMA_SERVER}")
    if not LLAMA_SERVER.exists():
        problems.append("llama-server.exe не найден — запусти .\\install.ps1")

    ok_model = MODEL.exists()
    size = MODEL.stat().st_size / (1024 ** 3) if ok_model else 0
    line(ok_model, f"модель: {MODEL.name} ({size:.2f} ГБ)" if ok_model else f"модель: {MODEL} — не найдена")
    if not ok_model:
        problems.append("GGUF-модель не найдена — запусти .\\install.ps1")
    elif size < 1.0:
        problems.append("файл модели подозрительно мал (<1 ГБ) — вероятно, загрузка не завершена")


def check_ports() -> None:
    section("4. Серверы (необязательно — их запускают отдельно)")
    model_ok = False
    try:
        with urllib.request.urlopen(LLAMA_URL, timeout=2) as response:
            body = response.read().decode("utf-8", errors="replace")
            model_ok = response.status == 200
            print(f"  [OK] llama-server на 8080 отвечает: {body[:80]}")
    except Exception:
        print("  [--] llama-server на 8080 не запущен (это нормально до шага 3 урока)")
    if not model_ok:
        warnings.append("llama-server не запущен: выполни .\\start_server.ps1 в отдельном окне")

    if can_connect(APP_PORT):
        print(f"  [i] порт {APP_PORT} занят — возможно, уже запущен веб-сервис модуля 1 или 4")
    else:
        print(f"  [--] порт {APP_PORT} свободен")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # чтобы русский текст был читаем
    except Exception:
        pass

    print("Проверка окружения курса «Локальный AI-инженер»")
    print(f"Корень репозитория: {ROOT}")

    check_python()
    check_packages()
    check_files()
    check_ports()

    print("\n" + "=" * 60)
    if problems:
        print("ЕСТЬ ПРОБЛЕМЫ, которые надо исправить:")
        for p in problems:
            print("  •", p)
    else:
        print("Базовые проверки пройдены — пакеты и файлы на месте.")

    if warnings:
        print("\nПредупреждения (не ошибки):")
        for w in warnings:
            print("  •", w)

    if not problems:
        print("\nДальше: запусти модель в отдельном окне (start_server.ps1) и первую команду из 0_basic_rag.")
    print("Подробности — в 00_setup/README.md")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
