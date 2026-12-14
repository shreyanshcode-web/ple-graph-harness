"""Universal model router supporting all 11 Google-sponsored models and custom/local LLMs."""

from __future__ import annotations

import os
from typing import Any, Optional

from ..config import SPONSORED_MODEL_FAMILIES
from .base import ModelProvider
from .harness_model import PLEAutonomousHarnessModel
from .providers import (
    AnthropicProvider,
    GeminiProvider,
    HuggingFaceKaggleProvider,
    MockEchoProvider,
    OpenAICompatibleProvider,
)


def resolve_model_provider(
    model_api: str,
    *,
    cache: Any = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> ModelProvider:
    """Resolve `model_api` string to the matching provider adapter.

    Examples:
    - `google-cloud/gemini-4-hydrogen` -> GeminiProvider (or proxy OpenAI-compat if only OPENAI_BASE_URL set)
    - `google-cloud/claude-opus-5-5` -> AnthropicProvider
    - `google-cloud/gpt-oss-120b` -> OpenAICompatibleProvider
    - `huggingface/Qwen/Qwen2.5-Coder-3B-Instruct` -> HuggingFaceKaggleProvider
    - `kaggle/google/gemma-4/Transformers/gemma-4-e2b-it` -> HuggingFaceKaggleProvider
    - `kaggle-hf/ple-cad-grpo-v1` -> HuggingFaceKaggleProvider
    - `ple-harness/cad-solver-v1` -> PLEAutonomousHarnessModel
    - `gemini/gemini-2.5-pro` -> GeminiProvider
    - `anthropic/claude-sonnet-4-5` -> AnthropicProvider
    - `openai/gpt-4.1` -> OpenAICompatibleProvider
    - `openai-compatible/qwen2.5-72b` -> OpenAICompatibleProvider
    - `ollama/llama3.3` -> OpenAICompatibleProvider (default http://localhost:11434/v1)
    - `mock/ple-deterministic` -> MockEchoProvider
    """
    spec = (model_api or "").strip()
    if not spec:
        return MockEchoProvider("mock/ple-deterministic", cache=cache)

    lower = spec.lower()
    if lower.startswith("mock/"):
        return MockEchoProvider(spec, cache=cache)
    if lower.startswith("ple-harness/"):
        return PLEAutonomousHarnessModel(spec, cache=cache)
    if lower.startswith(("huggingface/", "hf/", "kaggle/", "kaggle-hf/")):
        return HuggingFaceKaggleProvider(spec, base_url=base_url, api_key=api_key, cache=cache)

    if spec in SPONSORED_MODEL_FAMILIES:
        family = SPONSORED_MODEL_FAMILIES[spec]
        # Prefer MODEL_NAME injected by the PLE evaluator proxy when present, else bare model id.
        bare_id = (os.environ.get("MODEL_NAME") or "").strip() or spec.split("/", 1)[1]
        if family == "gemini":
            # In Stage 2 proxy, if neither GEMINI_API_KEY nor GOOGLE_GEMINI_BASE_URL is present
            # and no MODEL_BASE_URL is set, still configure GeminiProvider cleanly;
            # callers without credentials can explicitly pass mock/* for offline runs.
            return GeminiProvider(bare_id, base_url=base_url, api_key=api_key, cache=cache)
        if family == "anthropic":
            return AnthropicProvider(bare_id, base_url=base_url, api_key=api_key, cache=cache)
        return OpenAICompatibleProvider(bare_id, base_url=base_url, api_key=api_key, cache=cache)

    if "/" in spec:
        prefix, model_name = spec.split("/", 1)
    else:
        prefix, model_name = "openai-compatible", spec

    prefix_l = prefix.lower()
    if prefix_l in ("gemini", "google", "google-cloud"):
        if "claude" in model_name.lower():
            return AnthropicProvider(model_name, base_url=base_url, api_key=api_key, cache=cache)
        if any(x in model_name.lower() for x in ("gpt-", "llama", "glm", "gemma")):
            return OpenAICompatibleProvider(model_name, base_url=base_url, api_key=api_key, cache=cache)
        return GeminiProvider(model_name, base_url=base_url, api_key=api_key, cache=cache)

    if prefix_l == "anthropic":
        return AnthropicProvider(model_name, base_url=base_url, api_key=api_key, cache=cache)

    if prefix_l == "ollama":
        return OpenAICompatibleProvider(
            model_name,
            base_url=base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            api_key=api_key or "ollama",
            cache=cache,
        )

    return OpenAICompatibleProvider(model_name, base_url=base_url, api_key=api_key, cache=cache)
