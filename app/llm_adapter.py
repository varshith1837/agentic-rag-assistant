"""
llm_adapter.py
Abstraction layer supporting both Ollama (local) and Claude (Anthropic API).
Switch by setting LLM_PROVIDER env var to 'ollama' or 'claude'.
"""

import os
from typing import Optional


LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # 'ollama' or 'claude'
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")


def get_llm_response(prompt: str, system_prompt: Optional[str] = None, max_tokens: int = 1024) -> str:
    """
    Unified LLM call. Routes to Ollama or Claude based on LLM_PROVIDER.
    """
    if LLM_PROVIDER == "claude":
        return _call_claude(prompt, system_prompt, max_tokens)
    else:
        return _call_ollama(prompt, system_prompt, max_tokens)


def _call_claude(prompt: str, system_prompt: Optional[str], max_tokens: int) -> str:
    """Call Anthropic Claude API."""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        kwargs = {
            "model": CLAUDE_MODEL,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        message = client.messages.create(**kwargs)
        return message.content[0].text
    except Exception as e:
        return f"[Claude Error] {str(e)}"


def _call_ollama(prompt: str, system_prompt: Optional[str], max_tokens: int) -> str:
    """Call local Ollama model."""
    try:
        import ollama
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = ollama.chat(model=OLLAMA_MODEL, messages=messages)
        return response["message"]["content"]
    except Exception as e:
        return f"[Ollama Error] {str(e)}"


def get_provider_info() -> dict:
    return {
        "provider": LLM_PROVIDER,
        "model": CLAUDE_MODEL if LLM_PROVIDER == "claude" else OLLAMA_MODEL,
    }
