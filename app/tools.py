"""
tools.py
Defines all tools available to the agent:
  - calculator   : safe arithmetic evaluation
  - doc_retriever: semantic search over ingested documents
  - web_search   : stub (extend with real search API as needed)
"""

import ast
import math
import operator
import re
from typing import Any


# ── Safe Calculator ───────────────────────────────────────────────────────────

_SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "pi": math.pi,
    "e": math.e,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _SAFE_FUNCTIONS:
            return _SAFE_FUNCTIONS[node.id]
        raise ValueError(f"Unknown name: {node.id}")
    if isinstance(node, ast.BinOp):
        op = _SAFE_OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported operator: {node.op}")
        return op(_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op = _SAFE_OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator: {node.op}")
        return op(_safe_eval(node.operand))
    if isinstance(node, ast.Call):
        func = _safe_eval(node.func)
        if callable(func):
            args = [_safe_eval(a) for a in node.args]
            return func(*args)
        raise ValueError("Not callable")
    raise ValueError(f"Unsupported expression node: {type(node)}")


def calculator(expression: str) -> dict:
    """
    Safely evaluate a mathematical expression.
    Returns {"result": value, "expression": expr} or {"error": msg}.
    """
    expr = expression.strip()
    try:
        tree = ast.parse(expr, mode="eval")
        result = _safe_eval(tree.body)
        return {"result": result, "expression": expr}
    except Exception as e:
        return {"error": str(e), "expression": expr}


# ── Document Retriever ────────────────────────────────────────────────────────

def doc_retriever(query: str, top_k: int = 4) -> dict:
    """
    Retrieve relevant document chunks for the query using FAISS.
    Returns {"results": [...], "query": query}.
    """
    from app.rag_pipeline import retrieve
    results = retrieve(query, top_k=top_k)
    return {"query": query, "results": results}


# ── Web Search Stub ───────────────────────────────────────────────────────────

def web_search(query: str) -> dict:
    """
    Stub for web search. Replace with real API (SerpAPI, Tavily, etc.) as needed.
    """
    return {
        "query": query,
        "note": "Web search not configured. Set SERPAPI_KEY or integrate Tavily.",
        "results": [],
    }


# ── Tool Registry ─────────────────────────────────────────────────────────────

TOOLS = {
    "calculator": {
        "func": calculator,
        "description": (
            "Use for any arithmetic or math calculations. "
            "Input: a math expression string like '2 * (3 + 4)' or 'sqrt(144)'."
        ),
        "keywords": ["calculat", "compute", "math", "how much", "what is", "%", "+", "-", "*", "/", "^"],
    },
    "doc_retriever": {
        "func": doc_retriever,
        "description": (
            "Use to find information from uploaded documents / knowledge base. "
            "Input: a natural language question or search query."
        ),
        "keywords": ["document", "pdf", "file", "according to", "based on", "what does", "find", "search"],
    },
    "web_search": {
        "func": web_search,
        "description": (
            "Use to search the web for current or general information not in documents. "
            "Input: a search query string."
        ),
        "keywords": ["latest", "current", "today", "news", "search web", "online"],
    },
}


def select_tool(query: str) -> str:
    """
    Simple heuristic tool selector. Returns tool name.
    The agent's LLM makes the final call; this is the fallback.
    """
    q_lower = query.lower()

    # Math detection: contains operators or math words
    if re.search(r"[\d\s][\+\-\*/\^%][\d\s]", q_lower) or any(
        k in q_lower for k in ["calculat", "compute", " plus ", " minus ", " times ", " divided", "sqrt", "log("]
    ):
        return "calculator"

    if any(k in q_lower for k in ["latest", "current", "today", "news"]):
        return "web_search"

    return "doc_retriever"


def run_tool(tool_name: str, input_str: str) -> Any:
    """Execute a tool by name with the given input string."""
    if tool_name not in TOOLS:
        return {"error": f"Unknown tool: {tool_name}"}
    return TOOLS[tool_name]["func"](input_str)
