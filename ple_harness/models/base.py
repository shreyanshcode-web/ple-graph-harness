"""Universal model provider abstractions, token/cost tracking, and response types."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    cache_hits: int = 0
    estimated_cost_usd: float = 0.0

    def add(
        self,
        prompt: int,
        completion: int,
        *,
        cache_read: int = 0,
        cost_per_1m_in: float = 0.5,
        cost_per_1m_out: float = 1.5,
    ) -> None:
        self.prompt_tokens += max(0, prompt)
        self.completion_tokens += max(0, completion)
        self.cache_read_tokens += max(0, cache_read)
        self.total_tokens += max(0, prompt) + max(0, completion)
        self.calls += 1
        self.estimated_cost_usd += (
            max(0, prompt) * cost_per_1m_in + max(0, completion) * cost_per_1m_out
        ) / 1_000_000.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "input_tokens": self.prompt_tokens,
            "output_tokens": self.completion_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
        }


@dataclass
class ModelResponse:
    text: str
    model_id: str
    provider: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_read_tokens: int = 0
    cached: bool = False
    raw: Dict[str, Any] = field(default_factory=dict)


def clean_model_text(content: str) -> str:
    """Strip <think> tags and outer markdown JSON fences (from agent-users pattern)."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", content or "").strip()
    cleaned = cleaned.lstrip("\ufeff")
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned.strip()


def extract_json_object(content: str) -> Dict[str, Any]:
    """Robustly parse JSON from a model response even if surrounded by brief prose."""
    cleaned = clean_model_text(content)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        return {"data": parsed}
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned[match.start() :])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Could not extract valid JSON object from model output: {cleaned[:200]}")


class ModelProvider(ABC):
    """Unified interface across Gemini, Anthropic, OpenAI, Open-Weight, and Mock models."""

    def __init__(self, model_id: str, *, cache: Any = None) -> None:
        self.model_id = model_id
        self.cache = cache
        self.usage = ModelUsage()

    @property
    @abstractmethod
    def provider_name(self) -> str: ...

    @abstractmethod
    def _send_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float,
        max_tokens: Optional[int],
        json_mode: bool,
    ) -> ModelResponse: ...

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.2,
        max_tokens: Optional[int] = 4096,
        json_mode: bool = False,
        use_cache: bool = True,
    ) -> ModelResponse:
        cache_key = {
            "provider": self.provider_name,
            "model": self.model_id,
            "messages": messages,
            "temp": round(temperature, 3),
            "json_mode": json_mode,
        }
        if use_cache and self.cache is not None and temperature <= 0.25:
            cached = self.cache.get("llm_responses", cache_key)
            if cached is not None:
                self.usage.cache_hits += 1
                return ModelResponse(
                    text=cached["text"],
                    model_id=self.model_id,
                    provider=self.provider_name,
                    finish_reason=cached.get("finish_reason", "stop"),
                    prompt_tokens=cached.get("prompt_tokens", 0),
                    completion_tokens=cached.get("completion_tokens", 0),
                    cache_read_tokens=cached.get("cache_read_tokens", 0),
                    cached=True,
                )

        resp = self._send_chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        self.usage.add(resp.prompt_tokens, resp.completion_tokens, cache_read=resp.cache_read_tokens)

        if use_cache and self.cache is not None and temperature <= 0.25 and resp.text:
            self.cache.set(
                "llm_responses",
                cache_key,
                {
                    "text": resp.text,
                    "finish_reason": resp.finish_reason,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "cache_read_tokens": resp.cache_read_tokens,
                },
            )
        return resp

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: Optional[int] = 4096,
    ) -> Dict[str, Any]:
        resp = self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        return extract_json_object(resp.text)
