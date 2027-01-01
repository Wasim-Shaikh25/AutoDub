"""Stub-driven tests for the ISSUE-106 speed-lever drafts.

Run: ``PYTHONPATH=src python ISSUES/ISSUE-106/tests_106_speed.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1] / "src"
for _p in (str(_HERE), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from autodub.translate.base import Translator  # noqa: E402
from autodub.translate.result import TranslationResult  # noqa: E402


class _StubAdapter:
    """Records calls and replays canned complete_json payloads by substring."""

    def __init__(self, replies):
        self.replies = list(replies)  # [(substring, dict)]
        self.calls = 0

    def complete_json(self, prompt, *, system=None, temperature=0.0):
        self.calls += 1
        for needle, payload in self.replies:
            if needle in prompt:
                return payload
        return {}

    def complete_raw(self, prompt, *, system=None, temperature=0.0):
        self.calls += 1
        return ""

    def unload(self):
        pass


class _StubTranslator(Translator):
    """Counts load/unload cycles; echoes text as the 'translation'."""

    name = "stub"

    def __init__(self):
        self.loads = 0
        self.unloads = 0
        self.loaded = False

    def _ensure(self):
        if not self.loaded:
            self.loads += 1
            self.loaded = True

    def translate(self, text, **kw):
        self._ensure()
        return f"T:{text}"

    def translate_line(self, text, **kw):
        self._ensure()
        return TranslationResult(text=f"T:{text}", emotion="neutral",
                                 emotion_intensity=0.0)

    def translate_batch(self, items, **kw):
        self._ensure()
        return [self.translate_line(str(i.get("text") or "")) for i in items]

    def rewrite_concise(self, source_text, current_translation, **kw):
        self._ensure()
        return current_translation

    def rewrite_fuller(self, source_text, current_translation, **kw):
        self._ensure()
        return current_translation

    def repair_translation(self, source_text, current_translation, **kw):
        self._ensure()
        return current_translation

    def unload(self):
        self.unloads += 1
        self.loaded = False


# ---------------------------------------------------------------------------
# resident_llm
# ---------------------------------------------------------------------------

def test_residency_defers_unload() -> None:
    from resident_llm import ResidentTranslator

    stub = _StubTranslator()
    res = ResidentTranslator(stub)
    with res.residency():
        res.translate_line("a")
        res.unload()          # deferred — model stays
        res.translate_line("b")
        assert stub.loads == 1 and stub.unloads == 0
    assert stub.unloads == 1  # single real unload on window close
    res.translate_line("c")   # reloads lazily after unload
    assert stub.loads == 2


def test_nested_residency_and_no_pending() -> None:
    from resident_llm import ResidentTranslator

    stub = _StubTranslator()
    res = ResidentTranslator(stub)
    with res.residency():
        with res.residency():
            res.unload()
        res.unload()
        assert stub.unloads == 0
    assert stub.unloads == 1
    res.unload()
    assert stub.unloads == 2


def test_unload_outside_window_is_immediate() -> None:
    from resident_llm import ResidentTranslator

    stub = _StubTranslator()
    res = ResidentTranslator(stub)
    res.translate_line("x")
    res.unload()
    assert stub.unloads == 1 and stub.loaded is False


def test_force_unload_inside_window() -> None:
    from resident_llm import ResidentTranslator

    stub = _StubTranslator()
    res = ResidentTranslator(stub)
    with res.residency():
        res.translate_line("x")
        res.force_unload()
        assert stub.unloads == 1
        res.unload()          # pending again
    assert stub.unloads == 2


def test_resident_delegates_full_surface() -> None:
    from resident_llm import ResidentTranslator

    stub = _StubTranslator()
    res = ResidentTranslator(stub)
    assert res.translate("hi") == "T:hi"
    assert res.translate_line("hi").text == "T:hi"
    assert len(res.translate_batch([{"text": "a"}, {"text": "b"}])) == 2
    assert res.rewrite_concise("s", "t") == "t"
    assert res.repair_translation("s", "t") == "t"


# ---------------------------------------------------------------------------
# batch_llm_translate
# ---------------------------------------------------------------------------

def test_batch_translates_and_gaps_retry() -> None:
    from batch_llm_translate import translate_lines_batch

    items = [{"text": f"line {i}", "duration_s": 1.0} for i in range(10)]
    stub = _StubAdapter([("Lines:", {"lines": [
        {"index": i, "translation": f"out {i}", "emotion": "neutral",
         "intensity": 0.3}
        for i in range(0, 10, 2)  # even indices only → odd ones retry
    ]})])
    out = translate_lines_batch(items, source_lang="ko", target_lang="en",
                                adapter=stub, batch_size=4)
    assert stub.calls == 3  # 10 items / batch 4 → 3 calls
    assert out[0]["translation"] == "out 0" and out[8]["translation"] == "out 8"
    assert all(out[i] is None for i in (1, 3, 5, 7, 9))


def test_batch_failure_returns_nones() -> None:
    from batch_llm_translate import translate_lines_batch

    class _Boom:
        def complete_json(self, *a, **kw):
            raise RuntimeError("boom")

    items = [{"text": "a"}, {"text": "b"}]
    assert translate_lines_batch(items, source_lang="ko", target_lang="en",
                                 adapter=_Boom()) == [None, None]
    assert translate_lines_batch(items, source_lang="ko", target_lang="en",
                                 adapter=None) == [None, None]


def test_batch_skips_empty_and_bad_entries() -> None:
    from batch_llm_translate import translate_lines_batch

    items = [{"text": "real"}, {"text": "  "}, {"text": "real2"}]
    stub = _StubAdapter([("Lines:", {"lines": [
        {"index": 0, "translation": "ok", "emotion": "happy", "intensity": 0.9},
        {"index": 1, "translation": "never-sent"},
        {"index": 99, "translation": "out of range"},
        {"index": "x", "translation": "bad index"},
        {"index": 0, "translation": "dup ignored"},
        {"index": 2, "translation": ""},
    ]})])
    out = translate_lines_batch(items, source_lang="ko", target_lang="en",
                                adapter=stub)
    assert out[0]["translation"] == "ok" and out[0]["emotion"] == "happy"
    assert out[1] is None and out[2] is None
    assert stub.calls == 1


# ---------------------------------------------------------------------------
# speed_profile
# ---------------------------------------------------------------------------

def test_profile_16gb_picks_3b_resident() -> None:
    from speed_profile import LLM_3B, recommend_profile

    p = recommend_profile(total_vram_gib=16.0, free_vram_gib=14.0, lines=175)
    assert p["llm_model"] == LLM_3B and p["resident_llm"] is True
    assert p["one_shot_llm"] is True and p["llm_verify"] is False
    assert p["tts_workers"] >= 1 and p["chunks"] == 4
    assert p["notes"]


def test_profile_24gb_picks_7b() -> None:
    from speed_profile import LLM_7B, recommend_profile

    p = recommend_profile(total_vram_gib=24.0, free_vram_gib=22.0, lines=40)
    assert p["llm_model"] == LLM_7B and p["resident_llm"] is True
    assert p["chunks"] == 1


def test_profile_low_vram_nllb_only() -> None:
    from speed_profile import recommend_profile

    p = recommend_profile(total_vram_gib=8.0, free_vram_gib=7.0)
    assert p["llm_model"] == "" and p["one_shot_llm"] is False
    assert p["tts_workers"] >= 1


def test_format_cli() -> None:
    from speed_profile import format_cli, recommend_profile

    cli = format_cli(recommend_profile(total_vram_gib=16.0, free_vram_gib=14.0,
                                       lines=175))
    assert "--llm-model Qwen/Qwen2.5-3B-Instruct" in cli
    assert "--one-shot-llm" in cli and "--no-llm-verify" in cli
    assert "--tts-workers" in cli and "--chunks 4" in cli


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    sys.exit(1 if failures else 0)
