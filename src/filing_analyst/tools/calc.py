"""`calculator`: arithmetic over named inputs, with every step recorded (D-033).

The expression is parsed into a syntax tree and only these parts are evaluated:
numbers, names given in `inputs`, + - * / and ** (powers for growth rates such as
(end / start) ** (1 / 3) - 1), unary minus and parentheses. Anything else (a call,
an attribute, a name not given) is refused before any arithmetic runs. Nothing is
passed to `eval`.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import Any

OPS: dict[type[ast.operator], tuple[str, Callable[[float, float], float]]] = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
    ast.Div: ("/", operator.truediv),
    ast.Pow: ("**", operator.pow),
}
MAX_EXPONENT = 100.0
MAX_LENGTH = 500


class CalcError(ValueError):
    pass


def calculate(expression: str, inputs: dict[str, float] | None = None) -> dict[str, Any]:
    """The value of `expression`, and each operation in the order it was done."""
    inputs = inputs or {}
    if len(expression) > MAX_LENGTH:
        raise CalcError("expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"not an arithmetic expression: {e.msg}") from e
    steps: list[str] = []

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise CalcError(f"not a number: {node.value!r}")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in inputs:
                raise CalcError(f"unknown input {node.id!r}; give it in inputs")
            return float(inputs[node.id])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = ev(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = ev(node.left), ev(node.right)
            symbol, fn = OPS[type(node.op)]
            if symbol == "/" and right == 0:
                raise CalcError("division by zero")
            if symbol == "**" and abs(right) > MAX_EXPONENT:
                raise CalcError("exponent too large")
            try:
                result = fn(left, right)
            except (OverflowError, ValueError) as e:
                raise CalcError(f"{left} {symbol} {right}: {e}") from e
            if isinstance(result, complex) or not math.isfinite(result):
                raise CalcError(f"{left} {symbol} {right} has no real, finite value")
            steps.append(f"{left:,.6g} {symbol} {right:,.6g} = {result:,.6g}")
            return result
        raise CalcError(f"not allowed in an expression: {ast.dump(node)[:60]}")

    value = ev(tree)
    return {"expression": expression, "inputs": inputs, "result": value, "steps": steps}
