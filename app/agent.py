"""
agent.py
ReAct-style (Reason + Act) agentic loop.
The agent decides which tool to use, calls it, observes the result,
and produces a final grounded answer.
"""

import json
import re
from typing import Optional

from app.llm_adapter import get_llm_response
from app.tools import TOOLS, run_tool, select_tool


# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an intelligent assistant with access to tools.
For each user query, reason step-by-step, choose the best tool, observe the result, then answer.

Available tools:
{tool_descriptions}

Respond ONLY in this JSON format (no extra text):
{{
  "thought": "<your reasoning about what to do>",
  "tool": "<tool_name or 'none' if no tool needed>",
  "tool_input": "<input string for the tool, or empty string>",
  "final_answer": "<your final answer to the user, or empty string if waiting for tool result>"
}}

Rules:
- If the query requires a tool, set final_answer to "" and fill tool/tool_input.
- If you already have enough info (or tool='none'), set final_answer directly.
- Never make up facts — use retrieved context.
- Be concise and helpful.
"""

OBSERVATION_PROMPT = """You are an intelligent assistant. You called a tool and got a result.
Now produce the final answer based on the observation.

Original query: {query}
Tool used: {tool}
Tool input: {tool_input}
Observation: {observation}

Respond ONLY in this JSON format:
{{
  "thought": "<brief reflection on the observation>",
  "final_answer": "<your complete final answer to the user>"
}}
"""


def _build_tool_descriptions() -> str:
    lines = []
    for name, meta in TOOLS.items():
        lines.append(f"- {name}: {meta['description']}")
    return "\n".join(lines)


def _parse_json_response(text: str) -> dict:
    """Extract JSON from LLM response, handling markdown fences."""
    text = text.strip()
    # Strip ```json ... ``` fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Attempt to extract first { ... } block
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return {}


# ── Main Agent Function ───────────────────────────────────────────────────────

def run_agent(query: str, max_steps: int = 3) -> dict:
    """
    Run the ReAct agent loop.
    Returns:
      {
        "query": str,
        "steps": [...],          # reasoning trace
        "final_answer": str,
        "tool_used": str | None,
        "sources": [...],        # document sources if RAG was used
      }
    """
    steps = []
    tool_used = None
    sources = []

    # ── Step 1: Reasoning / Tool Selection ────────────────────────────────────
    system = SYSTEM_PROMPT.format(tool_descriptions=_build_tool_descriptions())
    step1_response = get_llm_response(query, system_prompt=system, max_tokens=512)
    step1 = _parse_json_response(step1_response)

    steps.append({"phase": "reason", "output": step1})

    thought = step1.get("thought", "")
    tool_name = step1.get("tool", "none").strip()
    tool_input = step1.get("tool_input", query).strip() or query
    final_answer = step1.get("final_answer", "").strip()

    # If LLM gave a direct answer with no tool needed
    if final_answer and tool_name in ("none", ""):
        return {
            "query": query,
            "steps": steps,
            "final_answer": final_answer,
            "tool_used": None,
            "sources": [],
        }

    # ── Step 2: Fallback tool selection if LLM didn't specify ─────────────────
    if tool_name not in TOOLS:
        tool_name = select_tool(query)
        tool_input = query

    # ── Step 3: Execute Tool ──────────────────────────────────────────────────
    tool_result = run_tool(tool_name, tool_input)
    tool_used = tool_name
    steps.append({"phase": "act", "tool": tool_name, "input": tool_input, "result": tool_result})

    # Collect sources for RAG results
    if tool_name == "doc_retriever" and isinstance(tool_result, dict):
        sources = [r.get("source", "") for r in tool_result.get("results", [])]

    # ── Step 4: Synthesize Final Answer ──────────────────────────────────────
    observation_str = json.dumps(tool_result, indent=2)
    obs_prompt = OBSERVATION_PROMPT.format(
        query=query,
        tool=tool_name,
        tool_input=tool_input,
        observation=observation_str,
    )
    step4_response = get_llm_response(obs_prompt, max_tokens=768)
    step4 = _parse_json_response(step4_response)

    steps.append({"phase": "synthesize", "output": step4})

    final_answer = step4.get("final_answer", "").strip()
    if not final_answer:
        # Graceful fallback: include raw observation
        final_answer = f"Tool '{tool_name}' returned: {observation_str}"

    return {
        "query": query,
        "steps": steps,
        "final_answer": final_answer,
        "tool_used": tool_used,
        "sources": list(set(s for s in sources if s)),
    }


def run_rag_only(query: str) -> dict:
    """Direct RAG query without agent loop — faster for pure document Q&A."""
    from app.rag_pipeline import retrieve

    results = retrieve(query)
    if not results:
        context = "No relevant documents found."
        sources = []
    else:
        context = "\n\n".join(
            f"[{r['source']}]\n{r['chunk']}" for r in results
        )
        sources = list({r["source"] for r in results})

    system = (
        "You are a helpful assistant. Answer the question based ONLY on the provided context. "
        "If the context doesn't contain the answer, say so clearly."
    )
    prompt = f"Context:\n{context}\n\nQuestion: {query}"
    answer = get_llm_response(prompt, system_prompt=system, max_tokens=768)

    return {
        "query": query,
        "final_answer": answer,
        "sources": sources,
        "tool_used": "doc_retriever",
        "steps": [],
    }
