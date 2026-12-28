"""OpenAI-compatible timing-aware translator with per-line emotion tags."""

from __future__ import annotations

import json
import logging
import re

import httpx

from autodub.emotion import clamp_intensity, infer_emotion_offline, normalize_emotion
from autodub.translate.base import (
    Translator,
    compress_english,
    condense_to_window,
    target_word_budget,
    upfront_budgets,
)
from autodub.translate.result import TranslationResult
from autodub.translate.verify import verify_llm_response, verify_translation_line

logger = logging.getLogger(__name__)

from autodub.emotion import EMOTION_LIST as _EMOTION_LIST  # noqa: E402


class LLMTranslator(Translator):
    name = "llm"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = 0.3
        self.verify_attempts = 3

    def translate(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        speaker: str = "",
    ) -> str:
        return self.translate_line(
            text,
            source_lang=source_lang,
            target_lang=target_lang,
            duration_s=duration_s,
            speaker=speaker,
        ).text

    def translate_line(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
        speaker: str = "",
    ) -> TranslationResult:
        budget, char_budget = upfront_budgets(duration_s)
        syllables = max(1, int(round(max(duration_s, 0.4) * 4.0)))
        last_reason = "unverified"
        last_raw = ""
        for attempt in range(max(1, int(self.verify_attempts))):
            strict = attempt > 0
            prompt = (
                f"Translate and duration-size the following {source_lang} dialogue into natural spoken {target_lang} in one shot.\n"
                f"Speaker: {speaker or 'unknown'}.\n"
                f"Target speaking window: {duration_s:.2f} seconds "
                f"(at most {budget} words / {char_budget} characters / {syllables} syllables). "
                f"Use concise spoken phrasing that fits the window on the first take. "
                f"Preserve full meaning and emotional tone. Do not add stage directions or filler.\n"
                f"Also detect the line's emotion as one of: {_EMOTION_LIST}.\n"
                f"Set emotion_intensity from 0.0 (flat) to 1.0 (extreme).\n"
                f'Return JSON only: {{"translation": "...", "emotion": "neutral", "emotion_intensity": 0.4}}\n'
            )
            if strict:
                prompt += (
                    "STRICT: output one JSON object only. No preface, no markdown, no notes, "
                    f"no {source_lang} script. The translation must be speakable {target_lang} dialogue.\n"
                )
            prompt += f"\nDialogue:\n{text}"
            self.temperature = 0.3 if attempt == 0 else (0.15 if attempt == 1 else 0.05)
            raw = self._complete_raw(prompt)
            last_raw = raw
            checked = verify_llm_response(
                raw,
                source_text=text,
                source_lang=source_lang,
                target_lang=target_lang,
                duration_s=duration_s,
            )
            if not checked.ok and checked.reason == "extreme_bloat" and checked.text:
                condensed = condense_to_window(
                    checked.text,
                    duration_s,
                    target_lang=target_lang,
                )
                checked = verify_translation_line(
                    condensed,
                    source_text=text,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    duration_s=duration_s,
                    raw=raw,
                )
            if checked.ok:
                payload = parse_translation_payload(raw)
                condensed = condense_to_window(
                    checked.text,
                    duration_s,
                    target_lang=target_lang,
                )
                return TranslationResult(
                    text=condensed or checked.text,
                    emotion=normalize_emotion(str(payload.get("emotion") or "neutral")),
                    emotion_intensity=clamp_intensity(payload.get("emotion_intensity"), 0.4),
                ).normalized()
            last_reason = checked.reason
            logger.warning(
                "Rejected LLM translation (attempt %s/%s, %s): %s",
                attempt + 1,
                self.verify_attempts,
                checked.reason,
                (checked.text or raw)[:240],
            )
        raise RuntimeError(f"LLM translation failed verification ({last_reason}): {last_raw[:240]}")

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
        budget = target_word_budget(duration_s)
        prompt = (
            f"The {target_lang} dub is too long: {tts_duration_s:.2f}s of speech for a "
            f"{duration_s:.2f}s window. Rewrite it more concisely in natural spoken {target_lang}.\n"
            f"Keep the meaning, emotion, and character voice. Target ~{budget} words.\n"
            f"Original ({source_lang}): {source_text}\n"
            f"Current ({target_lang}): {current_translation}\n"
            f'Return JSON only: {{"translation": "..."}}'
        )
        rewritten = self._verified_rewrite(
            prompt,
            source_text=source_text,
            source_lang=source_lang,
            target_lang=target_lang,
            duration_s=duration_s,
        )
        if rewritten:
            return rewritten
        return compress_english(current_translation, duration_s)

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
        budget = target_word_budget(duration_s)
        prompt = (
            f"The {target_lang} dub is too short: {tts_duration_s:.2f}s of speech for a "
            f"{duration_s:.2f}s window. Rewrite it slightly fuller in natural spoken {target_lang}.\n"
            f"Keep the full meaning, emotion, and character voice. Use conversational phrasing, "
            f"never filler nonsense. Target ~{budget} words so the line matches the speaker's mouth movement.\n"
            f"Original ({source_lang}): {source_text}\n"
            f"Current ({target_lang}): {current_translation}\n"
            f'Return JSON only: {{"translation": "..."}}'
        )
        rewritten = self._verified_rewrite(
            prompt,
            source_text=source_text,
            source_lang=source_lang,
            target_lang=target_lang,
            duration_s=duration_s,
        )
        if rewritten:
            return rewritten
        from autodub.translate.base import expand_english

        return expand_english(current_translation, duration_s, target_lang=target_lang)

    def repair_translation(
        self,
        source_text: str,
        current_translation: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
    ) -> str:
        """Rewrite a suspicious NLLB/subtitle line; empty string means keep the original."""
        budget = target_word_budget(duration_s)
        prompt = (
            f"Translate the original {source_lang} line into natural spoken {target_lang} dialogue.\n"
            f"Use the current draft only if it already matches the source meaning. "
            f"If the draft is garbled, truncated, repeats itself, or changes names/idioms, ignore it "
            f"and translate again from the source. Keep names and documentary terms accurate. "
            f"Target ~{budget} words. Do not add notes or filler.\n"
            f"Original ({source_lang}): {source_text}\n"
            f"Current ({target_lang}): {current_translation}\n"
            f'Return JSON only: {{"translation": "..."}}'
        )
        return self._verified_rewrite(
            prompt,
            source_text=source_text,
            source_lang=source_lang,
            target_lang=target_lang,
            duration_s=duration_s,
        )

    def judge_translation(
        self,
        source_text: str,
        current_translation: str,
        *,
        source_lang: str,
        target_lang: str,
        duration_s: float,
    ) -> tuple[str, str]:
        """Keep a faithful line. Rewrite only when the model says the draft is wrong."""
        budget = target_word_budget(duration_s)
        prompt = (
            f"Does this {target_lang} dub already mean the {source_lang} line?\n"
            f"If it is faithful, return verdict \"keep\" and repeat the current line.\n"
            f"If it is wrong, truncated, or changes the meaning, return verdict \"rewrite\" "
            f"and a new spoken {target_lang} line of about {budget} words.\n"
            f"Original ({source_lang}): {source_text}\n"
            f"Current ({target_lang}): {current_translation}\n"
            f'Return JSON only: {{"verdict": "keep", "translation": "..."}}'
        )
        raw = ""
        try:
            raw = self._complete_raw(prompt)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Meaning check failed (%s); keeping the current line", exc)
            return "keep", current_translation
        from autodub.translate.verify import parse_structured_output

        payload, err = parse_structured_output(raw)
        if err or not payload:
            return "keep", current_translation
        verdict = str(payload.get("verdict") or payload.get("action") or "").strip().lower()
        text = str(payload.get("translation") or "").strip()
        if verdict == "rewrite" and text:
            return "rewrite", text
        return "keep", current_translation

    def _verified_rewrite(
        self,
        prompt: str,
        *,
        source_text: str,
        source_lang: str,
        target_lang: str,
        duration_s: float,
    ) -> str:
        from autodub.translate.verify import verify_llm_response

        last = ""
        for attempt in range(max(1, int(self.verify_attempts))):
            self.temperature = 0.3 if attempt == 0 else 0.1
            raw = self._complete_raw(prompt if attempt == 0 else prompt + "\nSTRICT JSON only.")
            checked = verify_llm_response(
                raw,
                source_text=source_text,
                source_lang=source_lang,
                target_lang=target_lang,
                duration_s=duration_s,
            )
            if checked.ok:
                return checked.text
            last = checked.reason
            logger.warning("Rejected LLM rewrite (%s): %s", checked.reason, (checked.text or raw)[:200])
        logger.warning("LLM rewrite failed verification (%s)", last)
        return ""

    def _complete(self, prompt: str) -> str:
        payload = self._complete_payload(prompt)
        if payload.get("translation"):
            return str(payload["translation"]).strip()
        return ""

    def _complete_raw(self, prompt: str) -> str:
        payload_text = getattr(self, "_last_raw", "")
        parsed = self._complete_payload(prompt)
        raw = getattr(self, "_last_raw", "") or payload_text
        if raw:
            return raw
        if parsed:
            return json.dumps(parsed, ensure_ascii=False)
        return ""

    def _complete_payload(self, prompt: str) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "temperature": float(getattr(self, "temperature", 0.3)),
            "messages": [
                {
                    "role": "system",
                    "content": "You are a professional audiovisual translator for spoken dialogue dubbing.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        url = f"{self.base_url}/chat/completions"

        def _once() -> dict:
            with httpx.Client(timeout=self.timeout_s) as client:
                response = client.post(url, headers=headers, json=body)
                response.raise_for_status()
                return response.json()

        try:
            from autodub.retry import retry_call

            data = retry_call(_once, attempts=3, backoff_s=0.4, label="llm translate")
        except Exception as exc:
            logger.warning("LLM translator request failed: %s", exc)
            raise RuntimeError(f"LLM translator request failed: {exc}") from exc
        content = (
            ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        ).strip()
        self._last_raw = content
        return parse_translation_payload(content)


def parse_translation_payload(content: str) -> dict:
    if not content:
        return {}
    parsed = None
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                parsed = None
    if isinstance(parsed, dict):
        if parsed.get("translation"):
            parsed["translation"] = str(parsed["translation"]).strip()
        if "emotion" in parsed:
            parsed["emotion"] = normalize_emotion(str(parsed.get("emotion")))
        if "emotion_intensity" in parsed:
            parsed["emotion_intensity"] = clamp_intensity(parsed.get("emotion_intensity"))
        return parsed
    text = content.strip().strip('"')
    tag = infer_emotion_offline(text)
    return {"translation": text, "emotion": tag.emotion, "emotion_intensity": tag.intensity}
