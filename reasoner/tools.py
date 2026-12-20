"""Deterministic helpers. The LLM never does the final arithmetic on trust:
the executor writes each calculation as an expression, and Python recomputes it."""
import ast
import operator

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
_FUNCS = {"min": min, "max": max, "abs": abs, "round": round}


def safe_eval(expression: str, variables: dict | None = None) -> float:
    """Evaluate plain arithmetic like "18*60+5 - (14*60+30)".
    Only numbers, + - * / // % **, parentheses and min/max/abs/round are allowed,
    so model output can't run arbitrary code (no eval()).
    variables: optional names -> numbers, used to substitute an equation's solution back in."""
    variables = variables or {}

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in variables:
            return float(variables[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[walk(a) for a in node.args])
        raise ValueError(f"not allowed in a calculation: {ast.dump(node)[:60]}")

    return walk(ast.parse(expression.strip(), mode="eval"))


def numbers_match(a, b, tolerance: float = 1e-6) -> bool:
    try:
        return abs(float(a) - float(b)) <= tolerance
    except (TypeError, ValueError):
        return False
