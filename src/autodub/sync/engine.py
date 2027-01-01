"""Rewrite-first dialogue synchronization.

Rewriting is the timing control in both directions. The default stretch band is
zero, matching the v3.2 reference: fit the line by rewriting, then place it at
its original start. A caller can still open a polish band with max_stretch_pct.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

from autodub.models import DialogueSegment, SyncDecision
from autodub.sync.rewrite import capped_speed, stretch_bounds
from autodub.tts.timing_guard import LATE_TOLERANCE_S, compute_hard_max_end

LateLinePolicy = Literal["strict", "legacy"]


@dataclass
class SyncConfig:
    mode: str = "natural"
    min_gap_ms: int = 150
    same_speaker_gap_ms: int = 40
    max_stretch_pct: float = 0.0
    allow_hard_stretch: bool = False
    smooth_stretch_max: float = 1.0
    cautious_stretch_max: float = 1.0
    max_rewrite_attempts: int = 3
    max_borrow_ms: int = 1200
    max_borrow_before_ms: int = 0
    max_borrow_after_ms: int = 350
    allow_overlap: bool = True
    # Ported from the deleted layer_pipeline tree's v3.x/v3.6/late_line_fix.py (ISSUES.md items
    # 43/48/50/51/69), via tts/timing_guard.py's absolute-timestamp functions (Phase B).
    # This is the actual placement-layer ceiling the unification plan's section 1.5 calls for:
    # a line's PLACED end must never run more than `late_tolerance_ms` past its own
    # source-audio end (`clip.end`), mirroring layer_pipeline's `compute_hard_max_end`.
    #
    # Naming note (do not conflate, per the plan's explicit warning): this is a *different*
    # measurement from `min_gap_ms` above. `min_gap_ms` is the minimum silence between two
    # DIFFERENT lines; `late_tolerance_ms` is how far THIS line's own end may run past its own
    # source-audio end. Both happen to default to 150 in their respective source systems, which
    # is a coincidence of the ported numbers, not a shared meaning.
    #
    # Deliberately NOT applied to a line whose status is "natural_extend": that status means the
    # line legitimately borrowed real adjacent silence under `mode="natural"` (a src/autodub
    # capability layer_pipeline's monolithic architecture never had -- it placed every line
    # anchored to its own source timestamp with no silence-borrowing concept at all). Applying
    # layer_pipeline's hard ceiling to that status would silently disable natural-mode's own,
    # already-tested borrowing feature rather than fix a timing bug. The ceiling still applies to
    # every other status (`ok`, `polish`, `capped`, `short`), including the gap-violation and
    # hard-cap corrections below it, which is exactly the "runaway take" scenario the ceiling was
    # built for. See this phase's PR description for the full writeup of this decision.
    late_tolerance_ms: int = int(LATE_TOLERANCE_S * 1000)
    late_line_policy: LateLinePolicy = "strict"

    @property
    def min_gap_s(self) -> float:
        return self.min_gap_ms / 1000.0

    @property
    def late_tolerance_s(self) -> float:
        return self.late_tolerance_ms / 1000.0

    @property
    def same_speaker_gap_s(self) -> float:
        return self.same_speaker_gap_ms / 1000.0

    @property
    def max_borrow_s(self) -> float:
        return self.max_borrow_ms / 1000.0

    @property
    def max_borrow_before_s(self) -> float:
        return min(self.max_borrow_s, self.max_borrow_before_ms / 1000.0)

    @property
    def max_borrow_after_s(self) -> float:
        return min(self.max_borrow_s, self.max_borrow_after_ms / 1000.0)

    @property
    def min_speed(self) -> float:
        return stretch_bounds(self.max_stretch_pct)[0]

    @property
    def max_speed(self) -> float:
        return stretch_bounds(self.max_stretch_pct)[1]


@dataclass
class TimedClip:
    segment_id: str
    speaker: str
    start: float
    end: float
    tts_duration: float
    rewrite_count: int = 0
    layer: str = "foreground"


def sanitize_segments(segments: Sequence[DialogueSegment]) -> list[DialogueSegment]:
    """Sort by start time. Same-speaker overlaps are repaired; distinct speakers may overlap."""
    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    cleaned: list[DialogueSegment] = []
    last_end_by_speaker: dict[str, float] = {}
    for seg in ordered:
        start = max(0.0, float(seg.start))
        end = max(start + 0.04, float(seg.end))
        prev_end = last_end_by_speaker.get(seg.speaker)
        if prev_end is not None and start < prev_end:
            start = prev_end
            end = max(start + 0.04, end)
        cloned = DialogueSegment.from_dict(seg.to_dict())
        cloned.start = start
        cloned.end = end
        cleaned.append(cloned)
        last_end_by_speaker[seg.speaker] = end
    return cleaned


def _gap_after(prev_speaker: str, next_speaker: str, config: SyncConfig) -> float:
    if prev_speaker != next_speaker:
        return config.min_gap_s
    return config.same_speaker_gap_s


def _is_foreground(clip: TimedClip | SyncDecision) -> bool:
    layer = str(getattr(clip, "layer", "") or "foreground")
    return layer in {"", "foreground"}


def _neighbour_indices(clips: Sequence[TimedClip], index: int) -> tuple[int | None, int | None]:
    """Foreground lines only see other foreground neighbours. Background stays locked."""
    prev_i = None
    next_i = None
    if _is_foreground(clips[index]):
        for j in range(index - 1, -1, -1):
            if _is_foreground(clips[j]):
                prev_i = j
                break
        for j in range(index + 1, len(clips)):
            if _is_foreground(clips[j]):
                next_i = j
                break
        return prev_i, next_i
    prev_i = index - 1 if index else None
    next_i = index + 1 if index + 1 < len(clips) else None
    return prev_i, next_i


def compute_slacks(
    clips: Sequence[TimedClip],
    media_duration: float,
    config: SyncConfig,
) -> list[tuple[float, float]]:
    """Silence each line may borrow before/after without invading neighbour windows."""
    slacks: list[tuple[float, float]] = []
    n = len(clips)
    for i, clip in enumerate(clips):
        if not _is_foreground(clip):
            slacks.append((0.0, 0.0))
            continue
        prev_i, next_i = _neighbour_indices(clips, i)
        prev_end = clips[prev_i].end if prev_i is not None else 0.0
        next_start = clips[next_i].start if next_i is not None else max(media_duration, clip.end)
        if prev_i is not None and clip.start < prev_end:
            slack_before = 0.0
        else:
            reserved_before = _gap_after(clips[prev_i].speaker, clip.speaker, config) if prev_i is not None else 0.0
            slack_before = max(0.0, clip.start - prev_end - reserved_before)
        if next_i is not None and next_start < clip.end:
            slack_after = 0.0
        else:
            reserved_after = _gap_after(clip.speaker, clips[next_i].speaker, config) if next_i is not None else 0.0
            slack_after = max(0.0, next_start - clip.end - reserved_after)
        slacks.append(
            (
                min(slack_before, config.max_borrow_before_s),
                min(slack_after, config.max_borrow_after_s),
            )
        )
    _ = n
    return slacks


def available_window(
    clip: TimedClip,
    slack_before: float,
    slack_after: float,
    config: SyncConfig,
) -> float:
    original = max(0.04, clip.end - clip.start)
    if config.mode == "exact":
        return original
    return original + max(0.0, slack_before) + max(0.0, slack_after)


def needs_rewrite(
    tts_duration: float,
    window: float,
    config: SyncConfig,
) -> bool:
    if window <= 0:
        return True
    ratio = tts_duration / window
    return ratio > config.max_speed + 1e-9 or ratio < config.min_speed - 1e-9


def line_fits_window(
    tts_duration: float,
    window: float,
    config: SyncConfig,
) -> bool:
    """True when TTS can sit in `window` without another rewrite.

    Natural mode prefers human timing: a short line is accepted as-is, and a
    longer line is accepted when it still fits the original window plus any
    safe adjacent silence (within the polish band). Exact mode still uses the
    bidirectional polish-band check against the original window.
    """
    if window <= 0:
        return False
    if config.mode == "natural":
        return float(tts_duration) <= float(window) * config.max_speed + 1e-9
    return not needs_rewrite(tts_duration, window, config)


def classify_ratio(ratio: float, config: SyncConfig) -> str:
    if config.min_speed - 1e-9 <= ratio <= config.max_speed + 1e-9:
        return "polish"
    return "over"


def plan_placements(
    clips: Sequence[TimedClip],
    *,
    media_duration: float,
    config: SyncConfig | None = None,
) -> list[SyncDecision]:
    """Place lines at their original starts. Stretch stays off unless configured."""
    config = config or SyncConfig()
    ordered = sorted(clips, key=lambda c: (c.start, c.end, c.segment_id))
    slacks = compute_slacks(ordered, media_duration, config)
    decisions: list[SyncDecision] = []

    for i, clip in enumerate(ordered):
        slack_before, slack_after = slacks[i]
        original_duration = max(0.04, clip.end - clip.start)
        tts = max(0.04, float(clip.tts_duration))
        warnings: list[str] = []
        borrowed_before = 0.0
        borrowed_after = 0.0
        # clip.start/end are true speech bounds; VAD pad is never applied here.
        placed_start = clip.start
        window = original_duration

        if config.mode == "natural" and tts > original_duration and _is_foreground(clip):
            need = tts - original_duration
            borrowed_after = min(slack_after, need)
            need -= borrowed_after
            borrowed_before = min(slack_before, need, config.max_borrow_before_s)
            window = original_duration + borrowed_before + borrowed_after
            placed_start = clip.start - borrowed_before

        ratio_original = tts / original_duration
        ratio_window = tts / window if window else 99.0

        if abs(ratio_original - 1.0) <= 0.005 and tts <= original_duration + 1e-6:
            target = tts
            speed = 1.0
            status = "ok"
            placed_start = clip.start
            borrowed_before = borrowed_after = 0.0
        elif config.min_speed - 1e-9 <= ratio_original <= config.max_speed + 1e-9:
            target = original_duration
            speed = ratio_original
            status = "polish"
            placed_start = clip.start
            borrowed_before = borrowed_after = 0.0
        elif config.mode == "natural" and tts > original_duration and tts <= window + 1e-6:
            target = tts
            speed = 1.0
            status = "natural_extend"
        elif config.min_speed - 1e-9 <= ratio_window <= config.max_speed + 1e-9:
            target = window
            speed = ratio_window
            status = "polish"
        elif tts < original_duration * config.min_speed:
            speed = capped_speed(tts, original_duration, config.max_stretch_pct, config.allow_hard_stretch)
            target = tts / speed if speed else tts
            status = "capped" if clip.rewrite_count else "short"
            placed_start = clip.start
            borrowed_before = borrowed_after = 0.0
            if clip.rewrite_count:
                warnings.append(
                    f"still short after {clip.rewrite_count} rewrite(s); "
                    f"polish slowdown capped at {config.min_speed:.2f}x"
                )
        else:
            speed = capped_speed(tts, window, config.max_stretch_pct, config.allow_hard_stretch)
            target = tts / speed if speed else window
            status = "capped"
            warnings.append(
                f"duration ratio {ratio_original:.2f} outside ±{config.max_stretch_pct:.0f}% polish band; "
                "speed hard-capped after rewrite attempts"
            )

        placed_end = placed_start + target
        decisions.append(
            SyncDecision(
                segment_id=clip.segment_id,
                speaker=clip.speaker,
                original_start=clip.start,
                original_end=clip.end,
                original_duration=original_duration,
                tts_duration=tts,
                placed_start=placed_start,
                placed_end=placed_end,
                target_duration=target,
                stretch_ratio=(tts / target) if target else 1.0,
                speed_factor=speed,
                rewrite_count=clip.rewrite_count,
                borrowed_before=borrowed_before,
                borrowed_after=borrowed_after,
                sync_mode=config.mode,
                status=status,
                raw_duration=tts,
                layer=clip.layer,
                role=clip.layer,
                warnings=warnings,
            )
        )

    _enforce_gaps_and_overlap(decisions, ordered, media_duration, config)
    return decisions


def _original_overlap(a: TimedClip, b: TimedClip) -> bool:
    return a.start < b.end and b.start < a.end


def _enforce_gaps_and_overlap(
    decisions: list[SyncDecision],
    clips: Sequence[TimedClip],
    media_duration: float,
    config: SyncConfig,
) -> None:
    """Anchor foreground lines to their own acoustic onset. Never cascade a late push."""
    for i, decision in enumerate(decisions):
        clip = clips[i]
        if not _is_foreground(clip):
            # Background speech stays locked to the original timeline.
            decision.placed_start = clip.start
            decision.placed_end = clip.start + max(0.04, decision.target_duration)
            continue
        prev_i, next_i = _neighbour_indices(clips, i)
        overlapped_prev = bool(
            prev_i is not None
            and config.allow_overlap
            and clip.speaker != clips[prev_i].speaker
            and _original_overlap(clips[prev_i], clip)
        )
        overlapped_next = bool(
            next_i is not None
            and config.allow_overlap
            and clip.speaker != clips[next_i].speaker
            and _original_overlap(clip, clips[next_i])
        )

        # Always keep the line on its own original onset, plus at most the
        # PR #19 borrow into genuine silence. A previous long line never
        # pushes this one later.
        decision.placed_start = clip.start - min(max(0.0, decision.borrowed_before), config.max_borrow_before_s)
        if decision.placed_start < 0.0:
            decision.placed_start = 0.0

        if config.mode == "exact":
            decision.placed_start = clip.start
            max_end = clip.end if not overlapped_next else max(clip.end, decision.placed_end)
        else:
            if next_i is None:
                max_end = media_duration
            elif overlapped_next:
                max_end = max(media_duration, clip.end, decision.placed_end)
            else:
                max_end = clips[next_i].start - _gap_after(clip.speaker, clips[next_i].speaker, config)
            # Genuine original overlap may start slightly early; still never
            # inherit a cascade from the previous placed_end.

        if decision.placed_end > max_end + 1e-6 and not overlapped_next:
            allowed = max(0.04, max_end - decision.placed_start)
            needed = decision.tts_duration / allowed if allowed else 99.0
            speed = capped_speed(
                decision.tts_duration, allowed, config.max_stretch_pct, config.allow_hard_stretch
            )
            decision.speed_factor = speed
            decision.target_duration = decision.tts_duration / speed if speed else allowed
            decision.placed_end = decision.placed_start + decision.target_duration
            decision.stretch_ratio = decision.speed_factor
            if needed > config.max_speed + 1e-6:
                decision.status = "capped"
                decision.warnings.append("overrun held for variant rewrite; next line stays on its original onset")
        else:
            decision.placed_end = decision.placed_start + decision.target_duration

        if not config.allow_hard_stretch:
            lo, hi = config.min_speed, config.max_speed
            if decision.speed_factor > hi + 1e-6 or decision.speed_factor < lo - 1e-6:
                decision.speed_factor = min(hi, max(lo, decision.speed_factor))
                decision.target_duration = decision.tts_duration / decision.speed_factor
                decision.placed_end = decision.placed_start + decision.target_duration
                decision.stretch_ratio = decision.speed_factor
                decision.status = "capped"
        if (
            config.mode != "exact"
            and next_i is not None
            and not overlapped_next
            and decision.placed_end > max_end + 1e-6
        ):
            # Hard-cap the foreground end. Later lines stay on their own onsets.
            # Keep the line's own acoustic window. Crushing it to the leftover
            # gap is what made short replies inaudible and rushed.
            own_end = decision.placed_start + max(0.04, clip.end - clip.start)
            decision.placed_end = max(own_end, min(decision.placed_end, max_end))
            if decision.placed_end > max_end + 1e-6:
                decision.placed_end = max(own_end, max_end)
            decision.target_duration = decision.placed_end - decision.placed_start
            decision.status = "capped"

        # Late-tolerance ceiling (SyncConfig.late_tolerance_ms), ported from layer_pipeline's
        # compute_hard_max_end via tts/timing_guard.py (ISSUES.md items 43/48/50/51/69). This is
        # a SEPARATE check from the gap-based max_end logic above, and runs unconditionally
        # (including when overlapped_next is True) -- unlike the gap-based checks, which
        # deliberately skip overlapping lines entirely ("genuine original overlap may start
        # slightly early"). That skip is exactly the shape of item 48's original bug: an
        # overlapping line must still never end more than late_tolerance_ms past its OWN
        # source-audio end, even though it is explicitly allowed to run into the next speaker's
        # window. Exempted only for "natural_extend" (see SyncConfig.late_tolerance_ms docstring).
        if decision.status != "natural_extend":
            next_start_for_cap = clips[next_i].start if next_i is not None else media_duration
            late_cap = compute_hard_max_end(
                snap_start=decision.placed_start,
                source_active_end=clip.end,
                next_start=next_start_for_cap,
                total_duration=media_duration,
                is_overlapping=overlapped_prev or overlapped_next,
                timing_rule=config.late_line_policy,
                late_tolerance_s=config.late_tolerance_s,
            )
            if decision.placed_end > late_cap + 1e-6:
                allowed = max(0.04, late_cap - decision.placed_start)
                speed = capped_speed(
                    decision.tts_duration, allowed, config.max_stretch_pct, config.allow_hard_stretch
                )
                candidate_end = decision.placed_start + (decision.tts_duration / speed if speed else allowed)
                if candidate_end <= late_cap + 1e-6:
                    # A small additional speed-up keeps the audio intact and respects the ceiling.
                    decision.speed_factor = speed
                    decision.target_duration = decision.tts_duration / speed if speed else allowed
                    decision.placed_end = candidate_end
                    decision.stretch_ratio = decision.speed_factor
                else:
                    # Even the max permitted speed-up cannot fit it; hard-truncate like the
                    # gap-based ceiling above does in the same situation.
                    own_end = decision.placed_start + max(0.04, clip.end - clip.start)
                    decision.placed_end = max(own_end, late_cap)
                    decision.target_duration = decision.placed_end - decision.placed_start
                decision.status = "capped"
                decision.warnings.append(
                    f"late-tolerance ceiling applied: held within {config.late_tolerance_ms}ms "
                    "of this line's own source-audio end"
                )


def rewrite_budget_seconds(clip: TimedClip, slack_before: float, slack_after: float, config: SyncConfig) -> float:
    return available_window(clip, slack_before, slack_after, config)


def decisions_overlap(decisions: Iterable[SyncDecision], gap: float = 0.0) -> bool:
    ordered = sorted(decisions, key=lambda d: d.placed_start)
    for prev, curr in zip(ordered, ordered[1:]):
        if prev.speaker != curr.speaker and prev.placed_end > curr.placed_start + 1e-6:
            # Distinct speakers may overlap when the original timeline overlapped.
            continue
        if prev.placed_end + gap > curr.placed_start + 1e-6:
            return True
    return False
