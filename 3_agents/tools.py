"""
Модуль 3. Инструменты агента.

ИНСТРУМЕНТ (tool) — обычная Python-функция, которую мы «показываем» модели.
Модель не выполняет код сама: она лишь ПРОСИТ вызвать функцию с аргументами,
а выполнение делает наш код. Это безопасно и контролируемо.

Декоратор @tool превращает функцию в объект, понятный LangChain:
  - имя и описание уходят модели (по ним она решает, когда вызывать);
  - docstring важен — именно по нему модель понимает назначение инструмента.
"""

import ast
import operator

from langchain_core.tools import tool


# ---------- Безопасный калькулятор ----------

# Разрешаем только арифметику. НИКОГДА не используем eval() напрямую на вводе
# пользователя/модели — это дыра в безопасности.
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval(expression: str) -> float:
    """Считает арифметическое выражение, не позволяя выполнить произвольный код."""
    tree = ast.parse(expression, mode="eval").body

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            # Даже «безопасный» ast-калькулятор можно положить выражением
            # вида 9**9**9. Ограничиваем показатель степени разумным лимитом.
            left = _eval(node.left)
            right = _eval(node.right)
            if abs(right) > 100:
                raise ValueError("Слишком большой показатель степени")
            return left ** right
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Недопустимое выражение: {expression}")

    return _eval(tree)


def build_tools(kb):
    """
    Собрать набор инструментов для агента.

    kb — объект с методом .search(query, k), возвращающий список чанков.
    Инструменты замыкаются на kb, поэтому им доступна база знаний.
    """

    @tool
    def search_knowledge_base(query: str) -> str:
        """Ищет информацию в базе знаний магазина «Гаджет-Мастер».
        Используй для вопросов про гарантию, возврат, доставку, оплату, режим работы."""
        chunks = kb.search(query, k=3)
        if not chunks:
            return "Ничего не найдено."
        return "\n\n".join(c["text"] for c in chunks)

    @tool
    def calculator(expression: str) -> str:
        """Вычисляет арифметическое выражение, например '1500 * 12' или '30000 / 6'.
        Используй для любых расчётов вместо счёта в уме."""
        return str(safe_eval(expression))

    return [search_knowledge_base, calculator]
