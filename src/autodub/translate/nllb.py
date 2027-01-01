"""Offline NLLB-200 translator."""

from __future__ import annotations

import logging

from autodub.emotion import infer_emotion_offline
from autodub.languages import nllb_code
from autodub.translate.base import Translator, compress_target_text, condense_to_window, expand_target_text
from autodub.translate.result import TranslationResult
from autodub.vram import unload

logger = logging.getLogger(__name__)


class NLLBTranslator(Translator):
    name = "nllb"

    def __init__(self, model_name: str, device: str, cache_dir: str | None = None) -> None:
        self.model_name = model_name
        self.device = device
        self.cache_dir = cache_dir
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        logger.info("Loading NLLB model %s on %s", self.model_name, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, cache_dir=self.cache_dir)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, cache_dir=self.cache_dir)
        self._model.to(self.device)
        self._model.eval()

    def translate(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        speaker: str = "",
    ) -> str:
        self._load()
        assert self._tokenizer is not None and self._model is not None
        src = nllb_code(source_lang)
        tgt = nllb_code(target_lang)
        self._tokenizer.src_lang = src
        encoded = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        forced_bos = self._tokenizer.convert_tokens_to_ids(tgt)
        from autodub.retry import retry_call

        generated = retry_call(
            lambda: self._model.generate(
                **encoded,
                forced_bos_token_id=forced_bos,
                max_new_tokens=128,
            ),
            attempts=3,
            backoff_s=0.3,
            label="nllb generate",
        )
        out = self._tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
        # Honest empty: returning the source text leaks the source language into
        # the dub and passes downstream leak checks (ISSUE-106).
        return out

    def translate_batch(
        self,
        items: list[dict],
        *,
        source_lang: str,
        target_lang: str,
    ) -> list:
        from autodub.gpu import auto_whisper_batch_size
        from autodub.translate.result import TranslationResult

        if not items:
            return []
        self._load()
        assert self._tokenizer is not None and self._model is not None
        src = nllb_code(source_lang)
        tgt = nllb_code(target_lang)
        self._tokenizer.src_lang = src
        forced_bos = self._tokenizer.convert_tokens_to_ids(tgt)
        batch_size = max(1, int(auto_whisper_batch_size(self.device)))
        results: list[TranslationResult] = []
        from autodub.retry import retry_call

        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            texts = [str(item.get("text") or "") for item in chunk]
            encoded = self._tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            generated = retry_call(
                lambda enc=encoded: self._model.generate(
                    **enc,
                    forced_bos_token_id=forced_bos,
                    max_new_tokens=128,
                ),
                attempts=3,
                backoff_s=0.3,
                label="nllb batch generate",
            )
            decoded = self._tokenizer.batch_decode(generated, skip_special_tokens=True)
            for item, text, raw in zip(chunk, texts, decoded):
                # Honest empty like translate(): never fall back to source text.
                translated = (raw or "").strip()
                translated = condense_to_window(
                    translated,
                    float(item.get("duration_s") or 1.0),
                    target_lang=target_lang,
                )
                tag = infer_emotion_offline(text, lang=source_lang)
                results.append(TranslationResult(translated, tag.emotion, tag.intensity))
        return results

    def translate_line(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        speaker: str = "",
    ) -> TranslationResult:
        translated = self.translate(
            text,
            source_lang=source_lang,
            target_lang=target_lang,
            duration_s=duration_s,
            speaker=speaker,
        )
        translated = condense_to_window(
            translated,
            duration_s,
            target_lang=target_lang,
        )
        tag = infer_emotion_offline(text, lang=source_lang)
        return TranslationResult(translated, tag.emotion, tag.intensity)

    def rewrite_concise(
        self,
        source_text: str,
        current_translation: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        tts_duration_s: float,
    ) -> str:
        # NLLB has no instruction rewrite head. Never re-translate the source
        # language here: that path turned verified "Call 911." into Korea's 119.
        current = (current_translation or "").strip()
        if current:
            compressed = compress_target_text(current, duration_s, target_lang=target_lang)
            return compressed or current
        shorter = self.translate(
            source_text,
            source_lang=source_lang,
            target_lang=target_lang,
            duration_s=max(0.4, duration_s * 0.75),
        )
        return compress_target_text(shorter, duration_s, target_lang=target_lang)

    def rewrite_fuller(
        self,
        source_text: str,
        current_translation: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        tts_duration_s: float,
    ) -> str:
        current = (current_translation or "").strip()
        if current:
            expanded = expand_target_text(current, duration_s, target_lang=target_lang)
            return expanded or current
        fuller = self.translate(
            source_text,
            source_lang=source_lang,
            target_lang=target_lang,
            duration_s=max(duration_s, duration_s * 1.15),
        )
        return expand_target_text(fuller or current_translation, duration_s, target_lang=target_lang)

    def unload(self) -> None:
        model, tokenizer = self._model, self._tokenizer
        self._model = None
        self._tokenizer = None
        unload(model, tokenizer)
