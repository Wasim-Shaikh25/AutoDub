"""Single shared LLM completion adaptor used by every feature that calls an LLM.

One origin for prompt-completion: the remote OpenAI-compatible path and the local
4-bit Hugging Face path each implement the same small interface
(:meth:`LLMAdapter.complete_raw`), with retries handled once here instead of
duplicated per call site. ``translate/llm.py`` (:class:`~autodub.translate.llm.LLMTranslator`)
and ``translate/local_llm.py`` (:class:`~autodub.translate.local_llm.LocalLLMTranslator`) both
delegate to this module internally, and any other feature that needs an LLM call
(for example the language-agnostic speaker-age text inference in
``audio/speaker_age.py``, or the interjection check in ``translate/verify.py``) should
go through :func:`build_llm_adapter` / this module too, rather than opening a third,
independent HTTP or model-loading call site.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."


def parse_json_payload(content: str) -> dict:
    """Best-effort JSON object extraction from raw LLM text.

    Generic -- carries no translation-specific normalization (emotion tags, etc.);
    that stays local to ``translate/llm.py``'s ``parse_translation_payload``, which
    wraps this.
    """
    if not content:
        return {}
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.S)
        if not match:
            return {}
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return parsed if isinstance(parsed, dict) else {}


class LLMAdapter:
    """Common interface every LLM backend implements."""

    def complete_raw(
        self, prompt: str, *, system: str = DEFAULT_SYSTEM_PROMPT, temperature: float = 0.3
    ) -> str:
        raise NotImplementedError

    def complete_json(
        self, prompt: str, *, system: str = DEFAULT_SYSTEM_PROMPT, temperature: float = 0.3
    ) -> dict:
        return parse_json_payload(self.complete_raw(prompt, system=system, temperature=temperature))

    def unload(self) -> None:
        return None


class RemoteLLMAdapter(LLMAdapter):
    """OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 60.0) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    def complete_raw(
        self, prompt: str, *, system: str = DEFAULT_SYSTEM_PROMPT, temperature: float = 0.3
    ) -> str:
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "temperature": float(temperature),
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        url = f"{self.base_url}/chat/completions"

        def _once() -> dict:
            with httpx.Client(timeout=self.timeout_s) as client:
                response = client.post(url, headers=headers, json=body)
                response.raise_for_status()
                return response.json()

        from autodub.retry import retry_call

        try:
            data = retry_call(_once, attempts=3, backoff_s=0.4, label="llm complete")
        except Exception as exc:
            logger.warning("Remote LLM request failed: %s", exc)
            raise RuntimeError(f"Remote LLM request failed: {exc}") from exc
        return (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()


class LocalLLMAdapter(LLMAdapter):
    """4-bit (preferred) Hugging Face causal LM on the local GPU, CPU fallback."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cuda",
        cache_dir: str | None = None,
        load_in_4bit: bool = True,
        max_new_tokens: int = 256,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.cache_dir = cache_dir
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self._hf_model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._hf_model is not None and self._tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = self.model_name
        logger.info("Loading local LLM %s on %s (4-bit=%s)", model_name, self.device, self.load_in_4bit)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=self.cache_dir, trust_remote_code=True)
        kwargs: dict = {"cache_dir": self.cache_dir, "trust_remote_code": True}
        quantized = False
        if self.load_in_4bit and self.device == "cuda" and torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                kwargs["device_map"] = "auto"
                quantized = True
            except Exception as exc:  # noqa: BLE001 — bitsandbytes is optional
                logger.warning("4-bit load unavailable (%s); falling back to dense weights", exc)
        if not quantized:
            if self.device == "cuda" and torch.cuda.is_available():
                kwargs["torch_dtype"] = torch.float16
                kwargs["device_map"] = "auto"
            else:
                kwargs["torch_dtype"] = torch.float32
        self._hf_model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        if not quantized and "device_map" not in kwargs:
            self._hf_model.to(self.device)
        self._hf_model.eval()

    def complete_raw(
        self, prompt: str, *, system: str = DEFAULT_SYSTEM_PROMPT, temperature: float = 0.3
    ) -> str:
        from autodub.retry import retry_call

        def _once() -> str:
            return self._generate(prompt, system=system, temperature=temperature)

        try:
            return retry_call(_once, attempts=3, backoff_s=0.3, label="local llm complete")
        except Exception as exc:
            logger.warning("Local LLM completion failed: %s", exc)
            raise RuntimeError(f"Local LLM completion failed: {exc}") from exc

    def _generate(self, prompt: str, *, system: str, temperature: float) -> str:
        import torch

        self._load()
        assert self._hf_model is not None and self._tokenizer is not None
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        tokenizer = self._tokenizer
        if hasattr(tokenizer, "apply_chat_template"):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        inputs = tokenizer(text, return_tensors="pt")
        model_device = getattr(self._hf_model, "device", None)
        if model_device is None:
            try:
                model_device = next(self._hf_model.parameters()).device
            except Exception:
                model_device = self.device
        inputs = {k: v.to(model_device) for k, v in inputs.items()}
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "pad_token_id": getattr(tokenizer, "eos_token_id", None),
        }
        if temperature and temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
        else:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            output = self._hf_model.generate(**inputs, **gen_kwargs)
        prompt_len = int(inputs["input_ids"].shape[-1])
        generated = output[0][prompt_len:]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()

    def unload(self) -> None:
        import gc

        from autodub.vram import unload as _unload_models

        model, tokenizer = self._hf_model, self._tokenizer
        self._hf_model = None
        self._tokenizer = None
        _unload_models(model, tokenizer)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def build_llm_adapter(settings) -> LLMAdapter | None:
    """Pick the same backend ``translate/factory.py`` picks for the main translator:
    remote OpenAI-compatible server when ``settings.llm_base_url`` is set, else the
    local 4-bit model when VRAM allows, else ``None`` (caller must abstain/fallback).
    """
    from autodub.device import resolve_device
    from autodub.translate.llm_budget import local_llm_allowed, remote_llm_configured

    if remote_llm_configured(settings):
        return RemoteLLMAdapter(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_s=settings.llm_timeout_s,
        )
    allowed, reason = local_llm_allowed(settings)
    if not allowed:
        logger.info("No local LLM adaptor available (%s)", reason)
        return None
    try:
        return LocalLLMAdapter(
            settings.llm_model,
            device=resolve_device(settings.device),
            cache_dir=str(settings.models_dir / "hf"),
            load_in_4bit=bool(getattr(settings, "llm_4bit", True)),
        )
    except Exception as exc:  # noqa: BLE001 — optional feature, never fatal
        logger.info("Local LLM adaptor unavailable (%s)", exc)
        return None
