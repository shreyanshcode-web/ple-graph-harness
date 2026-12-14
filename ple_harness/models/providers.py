"""Concrete model providers for Google Gemini, Anthropic Claude, OpenAI-compatible, and Mock."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Optional

import httpx

from .base import ModelProvider, ModelResponse, clean_model_text


def _retry_or_openai_fallback(
    fn: Callable[[], httpx.Response],
    *,
    model_id: str,
    api_key: str,
    timeout_sec: float,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: Optional[int],
    json_mode: bool,
) -> tuple[Optional[httpx.Response], Optional[ModelResponse]]:
    """Run provider POST and transparently fall back to OPENAI_BASE_URL on 404/405/501 proxy mismatch."""
    try:
        return _retry_http(fn), None
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (404, 405, 501) and os.environ.get("OPENAI_BASE_URL"):
            oai = OpenAICompatibleProvider(
                model_id,
                base_url=os.environ["OPENAI_BASE_URL"],
                api_key=os.environ.get("OPENAI_API_KEY") or api_key,
                cache=None,
                timeout_sec=timeout_sec,
            )
            return None, oai._send_chat(
                messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
            )
        raise


def _retry_http(fn: Callable[[], httpx.Response], *, attempts: int = 3) -> httpx.Response:
    last_exc: Optional[Exception] = None
    delay = 0.75
    for attempt in range(attempts):
        try:
            resp = fn()
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                time.sleep(delay)
                delay *= 2
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1:
                time.sleep(delay)
                delay *= 2
                continue
            raise
    assert last_exc is not None
    raise last_exc


class OpenAICompatibleProvider(ModelProvider):
    """Supports OpenAI, gpt-oss-120b, glm-5.2, llama-4-maverick, gemma-4-26b, Ollama, vLLM."""

    def __init__(
        self,
        model_id: str,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        cache: Any = None,
        timeout_sec: float = 120.0,
    ) -> None:
        super().__init__(model_id, cache=cache)
        self.base_url = (
            base_url
            or os.environ.get("MODEL_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("MODEL_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "ple-proxy-token"
        )
        self.timeout_sec = timeout_sec

    @property
    def provider_name(self) -> str:
        return "openai-compatible"

    def _send_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float,
        max_tokens: Optional[int],
        json_mode: bool,
    ) -> ModelResponse:
        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        model_l = self.model_id.lower()
        is_gpt5_or_o = model_l.startswith(("gpt-5", "o1", "o3", "o4"))
        restricts_sampling = is_gpt5_or_o or ("opus-5" in model_l) or ("gemini-4" in model_l)

        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
        }
        if not restricts_sampling:
            payload["temperature"] = temperature
        if max_tokens is not None:
            key = "max_completion_tokens" if is_gpt5_or_o else "max_tokens"
            payload[key] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        def _post() -> httpx.Response:
            with httpx.Client(timeout=self.timeout_sec) as client:
                r = client.post(endpoint, headers=headers, json=payload)
                if r.status_code in (400, 422):
                    fallback_payload = dict(payload)
                    changed = False
                    if json_mode and "response_format" in r.text:
                        fallback_payload.pop("response_format", None)
                        changed = True
                    if "temperature" in fallback_payload and ("temperature" in r.text.lower() or "sampling" in r.text.lower()):
                        fallback_payload.pop("temperature", None)
                        changed = True
                    if changed:
                        return client.post(endpoint, headers=headers, json=fallback_payload)
                return r

        resp = _retry_http(_post)
        data = resp.json()
        choices = data.get("choices") or []
        text = ""
        finish_reason = "stop"
        if choices:
            msg = choices[0].get("message") or {}
            raw_content = msg.get("content", "")
            if isinstance(raw_content, list):
                text = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in raw_content
                )
            else:
                text = str(raw_content or "")
            finish_reason = choices[0].get("finish_reason") or "stop"

        usage = data.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        return ModelResponse(
            text=clean_model_text(text),
            model_id=self.model_id,
            provider=self.provider_name,
            finish_reason=finish_reason,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cache_read_tokens=int(prompt_details.get("cached_tokens") or usage.get("cache_read_tokens") or 0),
            raw=data,
        )


class GeminiProvider(ModelProvider):
    """Supports Google-sponsored Gemini models via GOOGLE_GEMINI_BASE_URL or MODEL_BASE_URL."""

    def __init__(
        self,
        model_id: str,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        cache: Any = None,
        timeout_sec: float = 120.0,
    ) -> None:
        super().__init__(model_id, cache=cache)
        self.base_url = (
            base_url
            or os.environ.get("GOOGLE_GEMINI_BASE_URL")
            or os.environ.get("MODEL_BASE_URL")
            or "https://generativelanguage.googleapis.com"
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("MODEL_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or "ple-proxy-token"
        )
        self.timeout_sec = timeout_sec

    @property
    def provider_name(self) -> str:
        return "gemini"

    def get_genai_client(self, *, api_key_override: Optional[str] = None) -> Any:
        """Return official `google.genai.Client` configured for Interactions API (v1)."""
        from google import genai

        key = (api_key_override or self.api_key or "").strip()
        if not key or key == "ple-proxy-token":
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or key
        kwargs: Dict[str, Any] = {"api_key": key}
        if self.base_url and self.base_url != "https://generativelanguage.googleapis.com":
            kwargs["http_options"] = {"base_url": self.base_url}
        return genai.Client(**kwargs)

    def create_interaction(
        self,
        *,
        input_payload: Any,
        model_override: Optional[str] = None,
        system_instruction: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        previous_interaction_id: Optional[str] = None,
        max_output_tokens: Optional[int] = 4096,
        api_key_override: Optional[str] = None,
        use_cache: bool = True,
    ) -> Any:
        """Invoke Gemini Interactions API (`client.interactions.create`) with Redis L1 caching."""
        clean_model = (model_override or self.model_id).removeprefix("google-cloud/").removeprefix("models/")
        cache_key = {
            "model": clean_model,
            "input": input_payload,
            "system_instruction": system_instruction or "",
            "tools": tools or [],
            "prev": previous_interaction_id or "",
        }
        if use_cache and self.cache is not None and not tools and not previous_interaction_id:
            cached = self.cache.get("gemini_interactions", cache_key)
            if cached is not None:
                self.usage.cache_hits += 1
                from types import SimpleNamespace

                return SimpleNamespace(
                    id=cached.get("id", "cached-int"),
                    output_text=cached.get("output_text", ""),
                    steps=[],
                    usage=SimpleNamespace(
                        total_input_tokens=cached.get("in_tok", 0),
                        total_output_tokens=cached.get("out_tok", 0),
                        total_cached_tokens=cached.get("in_tok", 0),
                    ),
                    cached=True,
                )

        client = self.get_genai_client(api_key_override=api_key_override)
        params: Dict[str, Any] = {
            "model": clean_model,
            "input": input_payload,
        }
        if system_instruction:
            params["system_instruction"] = system_instruction
        if tools:
            params["tools"] = tools
        if previous_interaction_id:
            params["previous_interaction_id"] = previous_interaction_id
        if max_output_tokens is not None:
            params["generation_config"] = {"max_output_tokens": max_output_tokens}

        interaction = client.interactions.create(**params)
        usage = getattr(interaction, "usage", None)
        in_tok = int(getattr(usage, "total_input_tokens", None) or 0) if usage is not None else 0
        out_tok = int(getattr(usage, "total_output_tokens", None) or 0) if usage is not None else 0
        cached_tok = int(getattr(usage, "total_cached_tokens", None) or 0) if usage is not None else 0
        if usage is not None:
            self.usage.add(in_tok, out_tok, cache_read=cached_tok)

        if use_cache and self.cache is not None and not tools and not previous_interaction_id:
            self.cache.set(
                "gemini_interactions",
                cache_key,
                {
                    "id": getattr(interaction, "id", ""),
                    "output_text": str(getattr(interaction, "output_text", "") or ""),
                    "in_tok": in_tok,
                    "out_tok": out_tok,
                },
            )
        return interaction

    def _send_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float,
        max_tokens: Optional[int],
        json_mode: bool,
    ) -> ModelResponse:
        # If evaluator proxy exposes an OpenAI-compatible path on OPENAI_BASE_URL without GOOGLE_GEMINI_BASE_URL
        if os.environ.get("OPENAI_BASE_URL") and not os.environ.get("GOOGLE_GEMINI_BASE_URL"):
            oai = OpenAICompatibleProvider(
                self.model_id,
                base_url=os.environ["OPENAI_BASE_URL"],
                api_key=os.environ.get("OPENAI_API_KEY") or self.api_key,
                cache=None,
                timeout_sec=self.timeout_sec,
            )
            return oai._send_chat(
                messages, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
            )

        clean_model = self.model_id.removeprefix("models/")
        endpoint = f"{self.base_url}/v1beta/models/{clean_model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        system_parts: List[str] = []
        contents: List[Dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            text = msg.get("content", "")
            if role == "system":
                system_parts.append(text)
            else:
                mapped_role = "model" if role == "assistant" else "user"
                contents.append({"role": mapped_role, "parts": [{"text": text}]})

        gen_cfg: Dict[str, Any] = {}
        if "gemini-4" not in clean_model.lower():
            gen_cfg["temperature"] = temperature
        if max_tokens is not None:
            gen_cfg["maxOutputTokens"] = max_tokens
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload: Dict[str, Any] = {
            "contents": contents or [{"role": "user", "parts": [{"text": ""}]}],
            "generationConfig": gen_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        def _post() -> httpx.Response:
            with httpx.Client(timeout=self.timeout_sec) as client:
                return client.post(endpoint, headers=headers, json=payload)

        resp, fallback = _retry_or_openai_fallback(
            _post,
            model_id=self.model_id,
            api_key=self.api_key,
            timeout_sec=self.timeout_sec,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        if fallback is not None:
            return fallback
        assert resp is not None
        data = resp.json()
        candidates = data.get("candidates") or []
        text = ""
        finish_reason = "stop"
        if candidates:
            parts = (candidates[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
            finish_reason = str(candidates[0].get("finishReason") or "STOP").lower()

        meta = data.get("usageMetadata") or {}
        return ModelResponse(
            text=clean_model_text(text),
            model_id=self.model_id,
            provider=self.provider_name,
            finish_reason=finish_reason,
            prompt_tokens=int(meta.get("promptTokenCount") or 0),
            completion_tokens=int(meta.get("candidatesTokenCount") or 0),
            cache_read_tokens=int(meta.get("cachedContentTokenCount") or 0),
            raw=data,
        )


class AnthropicProvider(ModelProvider):
    """Supports Claude Opus 5.5 and Anthropic-compatible endpoints."""

    def __init__(
        self,
        model_id: str,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        cache: Any = None,
        timeout_sec: float = 120.0,
    ) -> None:
        super().__init__(model_id, cache=cache)
        self.base_url = (
            base_url
            or os.environ.get("ANTHROPIC_BASE_URL")
            or os.environ.get("MODEL_BASE_URL")
            or "https://api.anthropic.com"
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("MODEL_API_KEY")
            or "ple-proxy-token"
        )
        self.timeout_sec = timeout_sec

    @property
    def provider_name(self) -> str:
        return "anthropic"

    def _send_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float,
        max_tokens: Optional[int],
        json_mode: bool,
    ) -> ModelResponse:
        endpoint = f"{self.base_url}/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        sys_msgs = [m["content"] for m in messages if m.get("role") == "system"]
        is_opus_5 = "opus-5" in self.model_id.lower()
        chat_msgs = [
            {
                "role": m.get("role", "user"),
                "content": [
                    {
                        "type": "text",
                        "text": m.get("content", ""),
                    }
                ],
            }
            for m in messages
            if m.get("role") != "system"
        ]
        if not chat_msgs:
            chat_msgs = [{"role": "user", "content": [{"type": "text", "text": "Proceed."}]}]
        # Mark newest message block for ephemeral prompt caching (up to 4 breakpoints allowed).
        chat_msgs[-1]["content"][0]["cache_control"] = {"type": "ephemeral"}

        if json_mode:
            sys_msgs.append("Respond strictly with a single valid JSON object and no markdown.")

        payload: Dict[str, Any] = {
            "model": self.model_id,
            "messages": chat_msgs,
            "max_tokens": max_tokens or (32000 if is_opus_5 else 16384),
        }
        # Strip temperature on Claude Opus 5.5 to avoid Stage 2 gateway HTTP 400 errors.
        if not is_opus_5:
            payload["temperature"] = temperature
        if sys_msgs:
            payload["system"] = [
                {
                    "type": "text",
                    "text": "\n\n".join(sys_msgs),
                    "cache_control": {"type": "ephemeral"},
                }
            ]

        def _post() -> httpx.Response:
            with httpx.Client(timeout=self.timeout_sec) as client:
                return client.post(endpoint, headers=headers, json=payload)

        resp, fallback = _retry_or_openai_fallback(
            _post,
            model_id=self.model_id,
            api_key=self.api_key,
            timeout_sec=self.timeout_sec,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        if fallback is not None:
            return fallback
        assert resp is not None
        data = resp.json()
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        usage = data.get("usage") or {}
        return ModelResponse(
            text=clean_model_text(text),
            model_id=self.model_id,
            provider=self.provider_name,
            finish_reason=str(data.get("stop_reason") or "stop"),
            prompt_tokens=int(usage.get("input_tokens") or 0),
            completion_tokens=int(usage.get("output_tokens") or 0),
            cache_read_tokens=int(usage.get("cache_read_input_tokens") or 0),
            raw=data,
        )


class HuggingFaceKaggleProvider(ModelProvider):
    """Unified HuggingFace Hub + Kaggle Models (+ Distilled GRPO Checkpoint) Provider.

    Supports:
    - Live HuggingFace Inference Router (`https://router.huggingface.co/v1`) when `HF_TOKEN`/`HUGGINGFACE_HUB_TOKEN` is set
    - Local downloaded HuggingFace / KaggleHub / QLoRA PEFT checkpoints when `transformers` + `PLE_LOCAL_HF_MODEL_DIR` exist
    - Zero-token offline fallback powered by the Kaggle GRPO RL checkpoint (`ple_cad_rl_policy.npz`) + `PLEAutonomousHarnessModel`
    """

    def __init__(
        self,
        model_id: str = "kaggle-hf/ple-cad-grpo-v1",
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        cache: Any = None,
        timeout_sec: float = 120.0,
    ) -> None:
        super().__init__(model_id, cache=cache)
        from ..rl.policy_engine import resolve_kaggle_hf_model_pair

        self.pair = resolve_kaggle_hf_model_pair(model_id)
        self.kaggle_model = self.pair["kaggle_model"]
        self.huggingface_repo_id = self.pair["huggingface_repo_id"]
        self.fallback_hf_repo_id = self.pair["fallback_hf_repo_id"]
        self.base_url = (
            base_url
            or os.environ.get("HF_INFERENCE_BASE_URL")
            or os.environ.get("HUGGINGFACE_BASE_URL")
            or "https://router.huggingface.co/v1"
        ).rstrip("/")
        self.api_key = (
            api_key
            or os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            or os.environ.get("HUGGINGFACE_API_KEY")
            or ""
        ).strip()
        self.timeout_sec = timeout_sec
        self._local_pipeline: Any = None
        self._offline_planner: Any = None

    @property
    def provider_name(self) -> str:
        return "huggingface-kaggle"

    def _get_offline_planner(self) -> Any:
        if self._offline_planner is None:
            from .harness_model import PLEAutonomousHarnessModel

            self._offline_planner = PLEAutonomousHarnessModel(
                f"ple-harness/cad-solver-v1 ({self.huggingface_repo_id})",
                cache=None,
            )
        return self._offline_planner

    def _try_local_transformers(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float,
        max_tokens: Optional[int],
    ) -> Optional[ModelResponse]:
        local_dir = (
            os.environ.get("PLE_LOCAL_HF_MODEL_DIR")
            or ("/kaggle/working/lora_cad_grpo" if os.path.isdir("/kaggle/working/lora_cad_grpo") else "")
        ).strip()
        if not local_dir or not os.path.isdir(local_dir):
            return None
        try:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            if self._local_pipeline is None:
                tok = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
                mdl = AutoModelForCausalLM.from_pretrained(local_dir, trust_remote_code=True)
                self._local_pipeline = (tok, mdl)
            tok, mdl = self._local_pipeline
            prompt = "\n".join(f"{m.get('role', 'user').upper()}: {m.get('content', '')}" for m in messages) + "\nASSISTANT:"
            inputs = tok(prompt, return_tensors="pt")
            with torch.no_grad():
                out = mdl.generate(
                    **inputs,
                    max_new_tokens=max_tokens or 512,
                    do_sample=(temperature > 0.05),
                    temperature=max(0.1, temperature) if temperature > 0.05 else 1.0,
                )
            gen_ids = out[0][inputs["input_ids"].shape[-1] :]
            text = tok.decode(gen_ids, skip_special_tokens=True)
            return ModelResponse(
                text=clean_model_text(text),
                model_id=self.model_id,
                provider=self.provider_name,
                finish_reason="stop",
                prompt_tokens=int(inputs["input_ids"].shape[-1]),
                completion_tokens=int(len(gen_ids)),
                raw={"backend": "local-transformers", "kaggle_model": self.kaggle_model, "huggingface_repo_id": self.huggingface_repo_id},
            )
        except Exception:
            return None

    def _send_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float,
        max_tokens: Optional[int],
        json_mode: bool,
    ) -> ModelResponse:
        # 1. Prefer locally mounted Kaggle / HuggingFace Transformers checkpoint if present
        local_resp = self._try_local_transformers(messages, temperature=temperature, max_tokens=max_tokens)
        if local_resp is not None:
            return local_resp

        # 2. If HF token (or explicit custom HF_INFERENCE_BASE_URL) is available, call HuggingFace Inference Router
        if self.api_key or os.environ.get("HF_INFERENCE_BASE_URL"):
            for repo_cand in (self.huggingface_repo_id, self.fallback_hf_repo_id):
                try:
                    oai = OpenAICompatibleProvider(
                        repo_cand,
                        base_url=self.base_url,
                        api_key=self.api_key or "hf-local-router",
                        cache=None,
                        timeout_sec=self.timeout_sec,
                    )
                    resp = oai._send_chat(
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        json_mode=json_mode,
                    )
                    resp.provider = self.provider_name
                    resp.model_id = f"hf/{repo_cand}"
                    resp.raw = {
                        **(resp.raw or {}),
                        "backend": "huggingface-router",
                        "kaggle_model": self.kaggle_model,
                        "huggingface_repo_id": repo_cand,
                    }
                    return resp
                except Exception:
                    if repo_cand == self.fallback_hf_repo_id:
                        break

        # 3. Deterministic offline GRPO checkpoint + autonomous domain solver fallback
        planner = self._get_offline_planner()
        plan_resp = planner._send_chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        return ModelResponse(
            text=plan_resp.text,
            model_id=self.model_id,
            provider=self.provider_name,
            finish_reason=plan_resp.finish_reason,
            prompt_tokens=plan_resp.prompt_tokens,
            completion_tokens=plan_resp.completion_tokens,
            raw={
                "backend": "kaggle-grpo-distilled-planner",
                "kaggle_model": self.kaggle_model,
                "huggingface_repo_id": self.huggingface_repo_id,
            },
        )


class MockEchoProvider(ModelProvider):
    """Deterministic zero-key provider for offline smoke tests, CI, and ablation replays."""

    def __init__(self, model_id: str = "mock/ple-deterministic", *, cache: Any = None) -> None:
        super().__init__(model_id, cache=cache)

    @property
    def provider_name(self) -> str:
        return "mock"

    def _send_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: float,
        max_tokens: Optional[int],
        json_mode: bool,
    ) -> ModelResponse:
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = m.get("content", "")
                break

        if json_mode or "sub_queries" in last_user.lower() or "json" in messages[0].get("content", "").lower():
            if "sub_queries" in messages[0].get("content", "").lower():
                body = json.dumps(
                    {
                        "sub_queries": [
                            "structural grid coordinates beam elevation",
                            "mechanical duct chilled water clearance",
                            "applicable building code clause",
                            "latest revision superseded parameters",
                        ]
                    }
                )
            elif "action" in messages[0].get("content", "").lower():
                body = json.dumps(
                    {
                        "thought": "Workspace scanned and graph memory verified; emitting final deliverable summary.",
                        "action": "finish",
                        "args": {
                            "summary": f"Completed engineering verification for request: {last_user[:140]}"
                        },
                    }
                )
            else:
                body = json.dumps({"ok": True, "summary": last_user[:160]})
        else:
            body = f"[MockProvider:{self.model_id}] Verified engineering plan for: {last_user[:180]}"

        return ModelResponse(
            text=body,
            model_id=self.model_id,
            provider=self.provider_name,
            finish_reason="stop",
            prompt_tokens=max(16, len(last_user) // 4),
            completion_tokens=max(12, len(body) // 4),
        )
