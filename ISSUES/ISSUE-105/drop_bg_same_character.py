"""drop_bg_same_character — ISSUE-105 replacement for the deleted post-cluster rule.

The problem (unchanged): a background chatter line attributed to a character who
also has a foreground line in the same window got stacked on top of that
character's own delivery — the character "talks over themselves." Old fix was a
post-cluster drop inside layer_pipeline's stacker; the feature returns as a
pure filter function the bg-speech discovery path calls before promotion.

Contract::

    drop_bg_same_character(bg_candidates, fg_windows)
        -> (kept, dropped)

- ``bg_candidates``: list of dicts with ``start``, ``end``, and ``speaker_id``
  (whatever the discovery stage produced).
- ``fg_windows``: list of dicts with ``start``, ``end``, ``speaker_id`` —
  the foreground lines already placed.
- A bg candidate is dropped when its speaker matches a foreground speaker whose
  window it overlaps (``overlap > 0``). Unknown speaker (``None``/"") is never
  dropped — attribution absence must not delete content.

Port plan: call inside ``discovery/background_speech.filter_bg_candidates``
before promotion, passing the dialogue segments' speaker assignments; each drop
also becomes a decision-ledger entry once the ledger lands.

Self-test: ``python ISSUES/ISSUE-105/drop_bg_same_character.py``
"""

from __future__ import annotations


def _overlaps(a: dict, b: dict) -> bool:
    return float(a.get("start", 0)) < float(b.get("end", 0)) and float(b.get("start", 0)) < float(a.get("end", 0))


def drop_bg_same_character(bg_candidates: list[dict], fg_windows: list[dict]) -> tuple[list[dict], list[dict]]:
    kept: list[dict] = []
    dropped: list[dict] = []
    for cand in bg_candidates:
        speaker = cand.get("speaker_id")
        clash = speaker and any(
            fg.get("speaker_id") == speaker and _overlaps(cand, fg) for fg in fg_windows
        )
        (dropped if clash else kept).append(cand)
    return kept, dropped


if __name__ == "__main__":
    fg = [
        {"start": 0.0, "end": 2.0, "speaker_id": "SPEAKER_00"},
        {"start": 3.0, "end": 4.0, "speaker_id": "SPEAKER_01"},
    ]
    bg = [
        {"start": 1.0, "end": 1.5, "speaker_id": "SPEAKER_00"},  # same speaker, overlaps -> drop
        {"start": 1.0, "end": 1.5, "speaker_id": "SPEAKER_02"},  # different speaker -> keep
        {"start": 1.0, "end": 1.5, "speaker_id": None},          # unattributed -> keep
        {"start": 5.0, "end": 6.0, "speaker_id": "SPEAKER_00"},  # same speaker, no overlap -> keep
    ]
    kept, dropped = drop_bg_same_character(bg, fg)
    assert len(kept) == 3 and len(dropped) == 1
    assert dropped[0]["speaker_id"] == "SPEAKER_00"
    print("drop_bg_same_character self-test OK")
