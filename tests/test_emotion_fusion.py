"""Tests for autodub.emotion_fusion, ported from the deleted layer_pipeline tree's
v3.x/v3.5.3/emotion_fusion.py (ISSUES.md items 65/76). No equivalent test file existed upstream
(confirmed: no test_emotion_fusion.py anywhere under the deleted layer_pipeline tree) -- these are new
tests written against the ported fuse_emotion()'s own documented behavior and the item 65/76 fix
it carries (DIMS_OVERRIDE_MIN_VAL_Z gating the dims-vs-category override separately from
dims_polarity()'s own sign margin).
"""

from __future__ import annotations

from autodub.emotion import EMOTIONS
from autodub.emotion_fusion import (
    DIMS_OVERRIDE_MIN_VAL_Z,
    canon,
    closest_category,
    dims_polarity,
    fuse_emotion,
    polarity_of,
    to_autodub_emotion,
)


def test_canon_normalizes_short_and_long_forms():
    assert canon("ang") == "angry"
    assert canon("<|HAP|>") == "happy"
    assert canon(None) == "unknown"
    assert canon("totally_unrecognized") == "unknown"


def test_polarity_of_matches_expected_signs():
    assert polarity_of("angry") == "neg"
    assert polarity_of("happy") == "pos"
    assert polarity_of("neutral") == "neu"
    assert polarity_of("unknown") == "neu"


def test_sensevoice_owns_category_when_confident():
    result = fuse_emotion({"sensevoice": {"cat": "ang", "conf": 0.92}}, lang="ko")
    assert result["final_emotion"] == "angry"
    assert result["category_owner"] == "sensevoice"
    assert result["fusion_reason"] == "category_owner_accepted"


def test_sensevoice_unknown_treated_as_neutral():
    result = fuse_emotion({"sensevoice": {"cat": "unknown", "conf": 0.9}}, lang="ko")
    assert result["final_emotion"] == "neutral"
    assert "sensevoice_unknown_as_neutral" in result["fusion_reason"]


def test_emotion2vec_tiebreaks_only_on_low_confidence():
    # High-confidence sensevoice: emotion2vec's disagreement must be rejected, not applied.
    confident = fuse_emotion(
        {"sensevoice": {"cat": "hap", "conf": 0.95}, "emotion2vec": {"cat": "ang", "conf": 0.99}},
        lang="ko",
        low_conf=0.55,
    )
    assert confident["final_emotion"] == "happy"

    # A genuinely low-confidence (non-"unknown") sensevoice category may be tie-broken by
    # emotion2vec when their polarities agree.
    uncertain = fuse_emotion(
        {"sensevoice": {"cat": "sad", "conf": 0.3}, "emotion2vec": {"cat": "ang", "conf": 0.8}},
        lang="ko",
        low_conf=0.55,
    )
    assert uncertain["final_emotion"] == "angry"
    assert "tiebreak_emotion2vec" in uncertain["fusion_reason"]

    # sensevoice "unknown" is special-cased to neutral/0.0-confidence BEFORE the tie-break step
    # runs, so emotion2vec's disagreement is rejected rather than applied -- a faithful port of
    # the original's exact branch order, not a design choice made in this port.
    from_unknown = fuse_emotion(
        {"sensevoice": {"cat": "unknown", "conf": 0.9}, "emotion2vec": {"cat": "ang", "conf": 0.8}},
        lang="ko",
        low_conf=0.55,
    )
    assert from_unknown["final_emotion"] == "neutral"
    assert "tiebreak_emotion2vec_rejected" in from_unknown["fusion_reason"]


def test_dims_override_item_65_76_requires_confident_magnitude():
    """Item 65/76: a low-magnitude val_z must NOT flip a non-sensevoice category label, even
    though dims_polarity()'s own 0.35 margin already decided a polarity sign. Only a val_z whose
    magnitude clears the separate, stricter DIMS_OVERRIDE_MIN_VAL_Z (0.55) threshold may do so."""
    # val_z = 0.40: clears dims_polarity()'s 0.35 sign margin (polarity = "pos"), but does NOT
    # clear DIMS_OVERRIDE_MIN_VAL_Z (0.55) -- the override must be blocked.
    low_mag = fuse_emotion(
        {"legacy": {"cat": "sad"}, "dims": {"val_z": 0.40, "aro_z": 0.0, "dom_z": 0.0}},
        lang="en",
    )
    assert low_mag["final_emotion"] == "sad", "low-magnitude val_z incorrectly overrode the category"
    assert "blocked_low_magnitude" in low_mag["fusion_reason"]

    # val_z = 0.70: clears BOTH dims_polarity()'s margin AND DIMS_OVERRIDE_MIN_VAL_Z -- override
    # should apply.
    high_mag = fuse_emotion(
        {"legacy": {"cat": "sad"}, "dims": {"val_z": 0.70, "aro_z": 0.0, "dom_z": 0.0}},
        lang="en",
    )
    assert high_mag["final_emotion"] != "sad"
    assert "dims_polarity_override" in high_mag["fusion_reason"]
    assert "blocked" not in high_mag["fusion_reason"]


def test_dims_override_thresholds_are_distinct_constants():
    """The two thresholds this fix depends on must stay genuinely different numbers -- collapsing
    them back into one would silently reintroduce the item 65/76 bug (see this module's own
    docstring and the unification plan's section 1.6 risk note)."""
    assert DIMS_OVERRIDE_MIN_VAL_Z == 0.55
    assert dims_polarity(0.40) == "pos"  # clears the 0.35 margin...
    assert 0.40 < DIMS_OVERRIDE_MIN_VAL_Z  # ...but not the separate, stricter override gate.


def test_dims_override_never_flips_angry_to_happy():
    """A confident, high-arousal negative category (angry) must never be flipped to happy by the
    dims override, regardless of val_z magnitude."""
    result = fuse_emotion(
        {"legacy": {"cat": "angry"}, "dims": {"val_z": 0.9, "aro_z": 1.5, "dom_z": 1.0}},
        lang="en",
    )
    assert result["final_emotion"] == "angry"
    assert "dims_polarity_override_blocked" in result["fusion_reason"]


def test_closest_category_picks_nearest_prototype():
    assert closest_category("pos", val_z=2.0, aro_z=2.0) in {"happy", "surprised"}
    assert closest_category("neg", val_z=-2.0, aro_z=2.0) in {"angry", "fearful"}


def test_intensity_from_dims_when_present():
    result = fuse_emotion(
        {"sensevoice": {"cat": "hap", "conf": 0.9}, "dims": {"val_z": 0.0, "aro_z": 1.0, "dom_z": 0.0}},
        lang="ko",
    )
    assert result["final_intensity"] is not None
    assert 0.0 <= result["final_intensity"] <= 1.0
    assert result["intensity_source"] == "wavlm-large-dim(arousal,dominance)"


def test_intensity_none_without_dims():
    result = fuse_emotion({"sensevoice": {"cat": "neu", "conf": 0.5}}, lang="ko")
    assert result["final_intensity"] is None
    assert result["intensity_source"] == "none"


def test_to_autodub_emotion_maps_real_categories_identically():
    for cat in ("angry", "happy", "neutral", "sad", "fearful", "disgusted", "surprised"):
        mapped = to_autodub_emotion(cat)
        assert mapped == cat
        assert mapped in EMOTIONS


def test_to_autodub_emotion_falls_back_sentinels_to_neutral():
    assert to_autodub_emotion("unknown") == "neutral"
    assert to_autodub_emotion("other") == "neutral"
    assert to_autodub_emotion(None) == "neutral"
