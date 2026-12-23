"""Local 4-bit Hugging Face translator for one-shot duration-sized dialogue."""

from __future__ import annotations

import gc
import logging
from pathlib import Path

from autodub.translate.llm import LLMTranslator, parse_translation_payload
from autodub.vram import unload

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_LLM = "Qwen/Qwen2.5-7B-Instruct"


class LocalLLMTranslator(LLMTranslator):
    """Run a 7B/8B instruct model on the local GPU, preferring 4-bit bitsandbytes."""

    name = "local-llm"

    def __init__(
        self,
        model_name: str = DEFAULT_LOCAL_LLM,
        *,
        device: str = "cuda",
        cache_dir: str | Path | None = None,
        load_in_4bit: bool = True,
        max_new_tokens: int = 256,
    ) -> None:
        super().__init__(base_url="", api_key="", model=model_name or DEFAULT_LOCAL_LLM)
        self.device = device
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self._hf_model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._hf_model is not None and self._tokenizer is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = self.model or DEFAULT_LOCAL_LLM
        logger.info("Loading local one-shot LLM %s on %s (4-bit=%s)", model_name, self.device, self.load_in_4bit)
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

    def _complete_payload(self, prompt: str) -> dict:
        from autodub.retry import retry_call

        def _once() -> dict:
            content = self._generate(prompt)
            self._last_raw = content
            return parse_translation_payload(content)

        try:
            return retry_call(_once, attempts=3, backoff_s=0.3, label="local llm translate")
        except Exception as exc:
            logger.warning("Local LLM translation failed: %s", exc)
            raise RuntimeError(f"Local LLM translation failed: {exc}") from exc

    def _complete_raw(self, prompt: str) -> str:
        self._complete_payload(prompt)
        return getattr(self, "_last_raw", "")

    def _generate(self, prompt: str) -> str:
        import torch

        self._load()
        assert self._hf_model is not None and self._tokenizer is not None
        messages = [
            {
                "role": "system",
                "content": "You are a professional audiovisual translator for spoken dialogue dubbing.",
            },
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
        with torch.no_grad():
            output = self._hf_model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=float(getattr(self, "temperature", 0.3)),
                pad_token_id=getattr(tokenizer, "eos_token_id", None),
            )
        prompt_len = int(inputs["input_ids"].shape[-1])
        generated = output[0][prompt_len:]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()

    def unload(self) -> None:
        model = self._hf_model
        tokenizer = self._tokenizer
        self._hf_model = None
        self._tokenizer = None
        unload(model, tokenizer)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
