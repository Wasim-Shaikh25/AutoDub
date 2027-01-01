"""Local 4-bit Hugging Face translator for one-shot duration-sized dialogue.

Model loading, generation and retries live in the shared adaptor
(``autodub.translate.llm_adapter.LocalLLMAdapter``) -- this class only adds the
translation-specific prompt wrapping on top of it.
"""

from __future__ import annotations

import logging
from pathlib import Path

from autodub.translate.llm import LLMTranslator, parse_translation_payload
from autodub.translate.llm_adapter import LocalLLMAdapter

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
        self._adapter = LocalLLMAdapter(
            self.model,
            device=device,
            cache_dir=self.cache_dir,
            load_in_4bit=load_in_4bit,
            max_new_tokens=max_new_tokens,
        )

    def _complete_payload(self, prompt: str) -> dict:
        try:
            content = self._adapter.complete_raw(
                prompt, system=self.SYSTEM_PROMPT, temperature=float(getattr(self, "temperature", 0.3))
            )
        except Exception as exc:
            logger.warning("Local LLM translation failed: %s", exc)
            raise RuntimeError(f"Local LLM translation failed: {exc}") from exc
        self._last_raw = content
        return parse_translation_payload(content)

    def _complete_raw(self, prompt: str) -> str:
        self._complete_payload(prompt)
        return getattr(self, "_last_raw", "")

    def translate_batch(
        self,
        items: list[dict],
        *,
        source_lang: str,
        target_lang: str,
    ) -> list:
        """One completion per ~8 lines instead of one per line (ISSUE-106).

        Lines the batch leaves ``None`` fall back to the per-line prompt — a
        malformed batch never fabricates or drops a translation.
        """
        from autodub.translate.batch_llm import translate_lines_batch
        from autodub.translate.result import TranslationResult

        rows = translate_lines_batch(
            items,
            source_lang=source_lang,
            target_lang=target_lang,
            adapter=self._adapter,
        )
        results: list[TranslationResult] = []
        for i, (item, row) in enumerate(zip(items, rows)):
            if row is not None:
                results.append(
                    TranslationResult(
                        text=row["translation"],
                        emotion=row["emotion"],
                        emotion_intensity=row["intensity"],
                    )
                )
                continue
            results.append(
                self.translate_line(
                    str(item.get("text") or ""),
                    source_lang=source_lang,
                    target_lang=target_lang,
                    duration_s=float(item.get("duration_s") or 1.0),
                    speaker=str(item.get("speaker") or ""),
                )
            )
        return results

    def unload(self) -> None:
        self._adapter.unload()
