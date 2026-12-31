from __future__ import annotations

from pathlib import Path

from autodub.config import get_settings
from autodub.models import DialogueSegment
from autodub.stages.transcribe import save_segments
from autodub.stages.translate import run_translate
from autodub.subtitles.meta import save_subtitle_meta
from autodub.translate.stub import StubTranslator


def test_nonverbal_line_skips_translation_and_keeps_source_text(tmp_path: Path):
    work = tmp_path / "work"
    save_segments(
        work,
        [
            DialogueSegment("seg_0000", 0.4, 2.0, "가지 마", translated="", speaker="SPEAKER_00"),
            DialogueSegment(
                "seg_0001", 2.4, 3.0, "haha ha", translated="", speaker="SPEAKER_01", is_nonverbal=True
            ),
        ],
    )
    save_subtitle_meta(work, {"subtitle_mode": "none", "cue_count": 0})
    settings = get_settings(backend="stub", translator="stub", device="cpu", source_lang="ko", target_lang="en")
    translated = run_translate(work, settings, translator=StubTranslator())

    by_id = {seg.id: seg for seg in translated}
    assert by_id["seg_0001"].translated == "haha ha"
    # Stub now passes source text through unchanged (phrase table removed, ISSUE-104).
    assert by_id["seg_0000"].translated == by_id["seg_0000"].text


def test_default_segment_is_not_nonverbal():
    seg = DialogueSegment(id="x", start=0.0, end=1.0, text="hi")
    assert seg.is_nonverbal is False
