"""Self-test suite for the ISSUE-104 draft modules — deterministic, no live LLM.

``_StubAdapter`` implements ``autodub.translate.llm_adapter.LLMAdapter``'s real
interface (``complete_raw`` + inherited ``complete_json``/``parse_json_payload``),
so these tests exercise the same JSON parsing path the live adapters use.

Run from the repo root:

    PYTHONPATH=src python ISSUES/ISSUE-104/tests_104.py

Exits non-zero on any failure. Each module also has its own ``__main__`` smoke
test using this stub.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

# Registry-folder scaffolding: self-locating src/ + this folder (dropped on port).
_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from autodub.translate.llm_adapter import LLMAdapter  # noqa: E402

import transcript_corrector  # noqa: E402
import line_lang_router  # noqa: E402
import llm_verify_checks  # noqa: E402
import llm_text_fit  # noqa: E402
import emotion_tagger  # noqa: E402
import speaker_gender_voter  # noqa: E402


class _StubAdapter(LLMAdapter):
    """Deterministic LLM adapter for tests.

    ``responses`` is a list of ``(needle, payload)`` pairs — the first needle
    found in the prompt wins. ``payload`` may be a raw string or a dict (sent as
    JSON). A callable may replace the list entirely. ``fail=True`` raises like a
    dead backend. Every call is recorded in ``calls`` as ``(prompt, system)``.
    """

    def __init__(self, responses=None, *, fail: bool = False) -> None:
        self.responses = responses if responses is not None else []
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    def complete_raw(self, prompt: str, *, system: str = "", temperature: float = 0.3) -> str:
        self.calls.append((prompt, system))
        if self.fail:
            raise RuntimeError("stub adapter failure")
        if callable(self.responses):
            out = self.responses(prompt)
        else:
            out = "{}"
            for needle, payload in self.responses:
                if needle in prompt:
                    out = payload
                    break
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)


def _failing() -> _StubAdapter:
    return _StubAdapter(fail=True)


# ---------------------------------------------------------------------------
# transcript_corrector
# ---------------------------------------------------------------------------

def test_corrector_happy_path() -> None:
    segs = [
        {"id": "a", "text": "thank you for watching", "avg_logprob": -2.0},
        {"id": "b", "text": "그래그래그래그래", "avg_logprob": -1.5},
        {"id": "c", "text": "엄마 나 갈게", "avg_logprob": -0.1},
        {"id": "d", "text": "x", "avg_logprob": -2.5},
    ]
    stub = _StubAdapter([("ASR segment", {"lines": [
        {"index": 0, "text": "", "drop": True},
        {"index": 1, "text": "그래", "drop": False},
        {"index": 2, "text": "엄마 나 갈게요", "drop": False},
        # index 3 skipped before the call; no entry needed
    ]})])
    out = transcript_corrector.correct_transcript_segments(segs, "ko", stub)
    assert out[0]["correction"]["drop_candidate"] is True
    assert out[0]["text"] == "thank you for watching"  # drop marks, never deletes
    assert out[1]["text"] == "그래" and out[1]["correction"]["changed"] is True
    assert out[2]["text"] == "엄마 나 갈게요"
    assert out[3]["correction"]["reason"] == "skipped_short"
    assert len(out) == 4
    # inputs not mutated
    assert segs[1]["text"] == "그래그래그래그래"


def test_corrector_never_loses_a_line() -> None:
    segs = [{"id": "a", "text": "hello world"}, {"id": "b", "text": "goodbye"}]
    for adapter in (None, _failing(), _StubAdapter([("ASR segment", "not json")]),
                    _StubAdapter([("ASR segment", {"unexpected": 1})])):
        out = transcript_corrector.correct_transcript_segments(segs, "en", adapter)
        assert [s["text"] for s in out] == ["hello world", "goodbye"]
        assert len(out) == 2
    none_out = transcript_corrector.correct_transcript_segments(segs, "en", None)
    assert all(s["correction"]["reason"] == "no_adapter" for s in none_out)


def test_corrector_validates_corrections() -> None:
    segs = [{"id": "a", "text": "short line"}]
    bloated = _StubAdapter([("ASR segment", {"lines": [
        {"index": 0, "text": "x" * 4000, "drop": False},
    ]})])
    out = transcript_corrector.correct_transcript_segments(segs, "en", bloated)
    assert out[0]["text"] == "short line"  # >4x growth rejected
    empty = _StubAdapter([("ASR segment", {"lines": [
        {"index": 0, "text": "", "drop": False},
        {"index": 99, "text": "ghost", "drop": False},
    ]})])
    out = transcript_corrector.correct_transcript_segments(segs, "en", empty)
    assert out[0]["text"] == "short line"  # empty correction rejected; bad index ignored


# ---------------------------------------------------------------------------
# line_lang_router
# ---------------------------------------------------------------------------

def test_router_mixed_language() -> None:
    texts = ["안녕하세요", "Hello there", "Bonjour", "", "이건 섞인 줄이야 okay"]
    stub = _StubAdapter([("ISO 639-1", {"lines": [
        {"index": 0, "lang": "ko"},
        {"index": 1, "lang": "en"},
        {"index": 2, "lang": "fr"},
        {"index": 4, "lang": "Korean"},  # names normalize through LANG_ALIASES
    ]})])
    out = line_lang_router.route_lines(texts, ("ko", "en"), stub)
    assert out[0] == {"lang": "ko", "in_scope": True}
    assert out[1] == {"lang": "en", "in_scope": False}
    assert out[2] == {"lang": "fr", "in_scope": False}
    assert out[3] == {"lang": "", "in_scope": False}
    assert out[4] == {"lang": "ko", "in_scope": True}


def test_router_auto_source() -> None:
    stub = _StubAdapter([("ISO 639-1", {"lines": [
        {"index": 0, "lang": "en"}, {"index": 1, "lang": "ja"},
    ]})])
    out = line_lang_router.route_lines(["a", "b"], ("auto", "en"), stub)
    assert out[0] == {"lang": "en", "in_scope": False}
    assert out[1] == {"lang": "ja", "in_scope": True}


def test_router_abstains_to_job_default() -> None:
    texts = ["some line"]
    for adapter in (None, _failing(), _StubAdapter([("ISO 639-1", {"oops": []})])):
        assert line_lang_router.route_lines(texts, ("ko", "en"), adapter) == [
            {"lang": "ko", "in_scope": True}
        ]
    und = _StubAdapter([("ISO 639-1", {"lines": [{"index": 0, "lang": "und"}]})])
    assert line_lang_router.route_lines(texts, ("ko", "en"), und) == [
        {"lang": "und", "in_scope": True}
    ]


# ---------------------------------------------------------------------------
# llm_verify_checks
# ---------------------------------------------------------------------------

def test_verify_meta_chatter() -> None:
    mod = llm_verify_checks
    chatty = _StubAdapter([("meta commentary", {"violation": True, "reason": "preface text"})])
    res = mod.check_meta_chatter("안녕", "Sure, here is the translation: Hello", "ko", "en", chatty)
    assert res["check"] == "meta_chatter" and res["verdict"] == "fail"
    assert res["reason"] == "preface text"
    clean = _StubAdapter([("meta commentary", {"violation": False, "reason": ""})])
    assert mod.check_meta_chatter("안녕", "Hello", "ko", "en", clean)["verdict"] == "pass"


def test_verify_source_leak() -> None:
    mod = llm_verify_checks
    leak = _StubAdapter([("still written", {"violation": True, "reason": "still Korean"})])
    res = mod.check_source_language_leak("안녕하세요", "안녕하세요", "ko", "en", leak)
    assert res["check"] == "source_language_leak" and res["verdict"] == "fail"
    clean = _StubAdapter([("still written", {"violation": False, "reason": "translated"})])
    assert mod.check_source_language_leak("안녕", "Hello", "ko", "en", clean)["verdict"] == "pass"


def test_verify_literal_gloss() -> None:
    mod = llm_verify_checks
    gloss = _StubAdapter([("word-for-word", {"violation": True, "reason": "mirrors order"})])
    res = mod.check_literal_gloss("나는 학교에 간다", "I school go", "ko", "en", gloss)
    assert res["check"] == "literal_gloss" and res["verdict"] == "fail"


def test_verify_abstain_semantics() -> None:
    mod = llm_verify_checks
    for adapter, reason in ((None, "no_adapter"), (_failing(), "adapter_failure"),
                            (_StubAdapter([("", {"unexpected": 1})]), "malformed_response")):
        res = mod.check_meta_chatter("a", "b", "ko", "en", adapter)
        assert res == {"check": "meta_chatter", "verdict": "abstain", "reason": reason}


def test_verify_run_all_and_interjection() -> None:
    mod = llm_verify_checks
    stub = _StubAdapter([("", {"violation": False, "reason": "clean"})])
    checks = mod.run_verify_checks("src", "cand", "ko", "en", stub)
    assert [c["check"] for c in checks] == [
        "meta_chatter", "source_language_leak", "literal_gloss", "fact_preservation"
    ]
    interj = _StubAdapter([("bare interjection", {"is_interjection": True})])
    assert mod.is_bare_interjection("Wait!", interj) is True
    assert mod.is_bare_interjection("Wait!", _StubAdapter([("bare", "junk")])) is False
    assert mod.is_bare_interjection("Wait!", None) is False
    assert mod.is_bare_interjection("Wait!", _failing()) is False


# ---------------------------------------------------------------------------
# llm_text_fit
# ---------------------------------------------------------------------------

def test_fit_compress_expand_condense() -> None:
    mod = llm_text_fit
    src = "You absolutely need to run away right now, hurry!"
    short = _StubAdapter([("speaking window", {"text": "Run, now!"})])
    assert mod.fit_text_to_window(src, 1.5, "en", short, "compress") == "Run, now!"
    fuller = _StubAdapter([("speaking window", {"text": "I really think we should go now."})])
    assert mod.fit_text_to_window("Go now.", 3.0, "en", fuller, "expand") == \
        "I really think we should go now."
    tight = _StubAdapter([("window", {"text": "We should leave."})])
    assert mod.fit_text_to_window("We should really just leave.", 1.5, "en", tight,
                                  "condense") == "We should leave."


def test_fit_never_returns_worse() -> None:
    mod = llm_text_fit
    src = "Meet me at 7 pm sharp"
    drop_num = _StubAdapter([("speaking window", {"text": "Meet me later."})])
    assert mod.fit_text_to_window(src, 1.5, "en", drop_num, "compress") == src
    grew = _StubAdapter([("speaking window", {"text": src + " and bring all your friends along too"})])
    assert mod.fit_text_to_window(src, 1.0, "en", grew, "compress") == src
    shrank = _StubAdapter([("speaking window", {"text": "Me."})])
    assert mod.fit_text_to_window(src, 4.0, "en", shrank, "expand") == src


def test_fit_failure_returns_input() -> None:
    mod = llm_text_fit
    src = "original line"
    assert mod.fit_text_to_window(src, 1.0, "en", None) == src
    assert mod.fit_text_to_window(src, 1.0, "en", _failing()) == src
    assert mod.fit_text_to_window(src, 1.0, "en", _StubAdapter([("", {"no_text": 1})])) == src
    assert mod.fit_text_to_window(src, 1.0, "en", _StubAdapter(), "bogus") == src
    assert mod.fit_text_to_window("", 1.0, "en", _StubAdapter()) == ""
    # signature-shape wrappers
    stub = _StubAdapter([("speaking window", {"text": "shorter."})])
    assert mod.compress_target_text_llm("a much much longer line", 1.0,
                                        target_lang="en", adapter=stub) == "shorter."


# ---------------------------------------------------------------------------
# emotion_tagger
# ---------------------------------------------------------------------------

def test_emotion_llm_path() -> None:
    mod = emotion_tagger
    stub = _StubAdapter([("emotional tone", {"emotion": "fear", "intensity": 2.0})])
    out = mod.tag_emotion("Don't leave me", ["Please."], stub)
    assert out == {"label": "fearful", "intensity": 1.0}
    assert "Please." in stub.calls[0][0]  # context window reaches the prompt


def test_emotion_fallbacks() -> None:
    mod = emotion_tagger
    # infer_emotion_offline punctuation rules remain the honest fallback
    assert mod.tag_emotion("Get out!", None, None) == {"label": "excited", "intensity": 0.7}
    assert mod.tag_emotion("I guess...", None, _failing()) == {"label": "sad", "intensity": 0.45}
    assert mod.tag_emotion("", None, _StubAdapter()) == {"label": "neutral", "intensity": 0.0}
    unknown = _StubAdapter([("emotional tone", {"emotion": "zesty", "intensity": 0.9})])
    assert mod.tag_emotion("whatever", None, unknown)["label"] == "neutral"


# ---------------------------------------------------------------------------
# speaker_gender_voter
# ---------------------------------------------------------------------------

def test_gender_voter_tally() -> None:
    mod = speaker_gender_voter
    lines = ["오빠 나 배고파", "빨리 와", "언니 고마워", "응"]
    stub = _StubAdapter([("ONE character", {"lines": [
        {"index": 0, "evidence": "female", "reason": "oppa"},
        {"index": 1, "evidence": "neutral", "reason": "no cue"},
        {"index": 2, "evidence": "male", "reason": "unnie → male speaker"},
        {"index": 3, "evidence": "banana", "reason": "bad value ignored"},
        {"index": 9, "evidence": "female", "reason": "out of range ignored"},
    ]})])
    votes = mod.llm_text_gender_votes(lines, "ko", stub)
    assert votes == {"male": 1, "female": 1, "neutral": 1}


def test_gender_voter_abstains() -> None:
    mod = speaker_gender_voter
    zero = {"male": 0, "female": 0, "neutral": 0}
    lines = ["line one", "line two"]
    assert mod.llm_text_gender_votes(lines, "ko", None) == zero
    assert mod.llm_text_gender_votes(lines, "ko", _failing()) == zero
    assert mod.llm_text_gender_votes(lines, "ko", _StubAdapter([("", {"oops": 1})])) == zero
    assert mod.llm_text_gender_votes(["", "   "], "ko", _StubAdapter()) == zero


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def _all_tests() -> list[tuple[str, object]]:
    return [(name, fn) for name, fn in sorted(globals().items())
            if name.startswith("test_") and callable(fn)]


def main() -> int:
    tests = _all_tests()
    failures = 0
    for name, fn in tests:
        try:
            fn()
        except Exception:  # noqa: BLE001 — report every failure, keep going
            failures += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            print(f"PASS {name}")
    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
