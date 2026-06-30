"""LLM provider factory.

Returns a LangChain chat model for the configured LLM_PROVIDER / LLM_MODEL
so the generator is swappable for the cross-model comparison in the plan.
Currently wired for Anthropic (Claude). API keys load from .env.

Note: Opus 4.8 rejects temperature/top_p/top_k (400), so none are set —
ChatAnthropic omits them by default. Extended thinking is left off for low
latency; the prompt instructs answer-only output to keep responses clean.

Public API:
    get_llm() -> BaseChatModel
"""

from __future__ import annotations

from functools import lru_cache

from dotenv import load_dotenv

import config

load_dotenv()  # pull ANTHROPIC_API_KEY (etc.) from .env, first search in current directory, then parent directories


_PROVIDER_PREFIXES = {  # Infer the provider from a model id when not given
    "claude": "anthropic",
    "gpt": "openai",
    "o1": "openai",
    "o3": "openai",
    "o4": "openai",
}


def infer_provider(model: str) -> str:
    """Best-effort provider from a model id (e.g. 'gpt-4o' -> 'openai')."""
    m = model.lower()
    for prefix, provider in _PROVIDER_PREFIXES.items():
        if m.startswith(prefix):
            return provider
    raise ValueError(
        f"Cannot infer provider from model id {model!r}; pass the provider explicitly."
    )


@lru_cache(maxsize=None)  # Cache one client per (provider, model, max_tokens)
def build_llm(provider: str, model: str, max_tokens: int | None = None):
    """Return a chat model for an explicit provider + model id.

    This is the swappable core: get_llm() uses the config defaults, while the
    eval runner, QA generator, and report generator can request a specific
    model directly. `max_tokens` overrides the default output cap (e.g. the
    report generator passes config.REPORT_MAX_TOKENS for long reports).
    """
    provider = provider.lower()
    max_tokens = config.LLM_MAX_TOKENS if max_tokens is None else max_tokens

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,  # e.g. claude-opus-4-8 / claude-sonnet-4-6
            max_tokens=max_tokens,  # Max output length
            timeout=60,  # Request timeout in seconds
            max_retries=8,  # Retry on rate limit (429) errors with backoff
        )  # reads ANTHROPIC_API_KEY from .env

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        # Use whatever id your OpenAI account serves (e.g. gpt-4o, gpt-4o-mini).
        # Temperature is left unset so reasoning models that reject a custom
        # value don't 400; langchain-openai maps max_tokens to the right field.
        return ChatOpenAI(
            model=model,  # OpenAI model id
            max_tokens=max_tokens,  # Max output length
            timeout=60,  # Request timeout in seconds
            max_retries=8,  # Retry on rate limit (429) errors with backoff
        )  # reads OPENAI_API_KEY from .env

    # Other providers (deepseek / qwen / ollama) can be wired here
    raise NotImplementedError(f"LLM provider not yet wired: {provider}")


def get_llm():
    """Return the chat model for the configured provider (config defaults)."""
    return build_llm(config.LLM_PROVIDER, config.LLM_MODEL)
