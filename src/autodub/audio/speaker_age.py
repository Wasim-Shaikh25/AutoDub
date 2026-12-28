"""Age group per speaker cluster, from independent votes (like gender fusion).

Age groups: child, teen, young_adult, adult, senior. Voters:

* Korean address terms in the next line by another speaker (할아버지, 아저씨, 학생, 꼬마 ...)
* self-reference cues in the speaker's own lines (손주, 숙제, 선배 ...)
* the existing child rule (pitch / spectrum) from gender detection
* optional on-screen face age (InsightFace) and an optional neural voice-age model

Every vote is recorded so a person can review it. With no evidence the group is
``unknown`` and downstream code treats the speaker as an adult. Acoustic age from
the voice alone is weak, so text cues are low-weight and the neural/face voters are
optional and abstain when their model is missing.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from autodub.models import DialogueSegment

logger = logging.getLogger(__name__)

AGE_CHILD = "child"
AGE_TEEN = "teen"
AGE_YOUNG = "young_adult"
AGE_ADULT = "adult"
AGE_SENIOR = "senior"
AGE_UNKNOWN = "unknown"
AGE_GROUPS = (AGE_CHILD, AGE_TEEN, AGE_YOUNG, AGE_ADULT, AGE_SENIOR)

AgeVoter = Callable[[str, list[DialogueSegment], np.ndarray, int], "AgeVote | None"]
_AGE_VOTERS: list[AgeVoter] = []


def age_to_group(age: float) -> str:
    if age < 13:
        return AGE_CHILD
    if age < 20:
        return AGE_TEEN
    if age < 36:
        return AGE_YOUNG
    if age < 60:
        return AGE_ADULT
    return AGE_SENIOR


def norm_age_group(value: str | None) -> str:
    v = re.sub(r"[\s\-]+", "_", str(value or "").strip().lower())
    aliases = {
        "kid": AGE_CHILD, "young": AGE_YOUNG, "youngadult": AGE_YOUNG, "young_adult": AGE_YOUNG,
        "teenager": AGE_TEEN, "adolescent": AGE_TEEN, "middle_aged": AGE_ADULT, "middle": AGE_ADULT,
        "elderly": AGE_SENIOR, "old": AGE_SENIOR, "elder": AGE_SENIOR,
    }
    v = aliases.get(v, v)
    return v if v in AGE_GROUPS else AGE_UNKNOWN


@dataclass
class AgeVote:
    name: str
    group: str
    weight: float
    detail: str = ""


@dataclass
class AgeDecision:
    speaker: str
    group: str
    confidence: float
    review: bool
    votes: list[AgeVote] = field(default_factory=list)
    source: str = "fusion"

    def to_dict(self) -> dict:
        data = asdict(self)
        data["votes"] = [asdict(v) for v in self.votes]
        return data


def register_age_voter(voter: AgeVoter) -> None:
    _AGE_VOTERS.append(voter)


# --- text evidence -------------------------------------------------------------

_END = r"(?:님|이|가|은|는|을|를|한테|께|도|야|,|!|\?|\.|\s|$)"
# A term used to call someone ends the phrase or is followed by a space/comma. Subject, object
# and "to" particles (할머니가 그러셨어, 할머니께 드려) mean the person is being talked about.
_VOCATIVE_END = r"(?:님|야|,|!|\?|\.|\s|$)"


def _term(words: str, end: str = _END) -> re.Pattern:
    return re.compile(rf"(?<![가-힣])(?:{words}){end}")


# What the NEXT speaker calls this speaker.
_ADDRESSED = [
    (AGE_SENIOR, 1.0, _term("할아버지|할머니|할아범|할멈|어르신|노인", _VOCATIVE_END)),
    (AGE_ADULT, 0.8, _term("아저씨|아줌마|아주머니|사모님|사장님", _VOCATIVE_END)),
    (AGE_YOUNG, 0.6, _term("아가씨|총각|청년|젊은이", _VOCATIVE_END)),
    (AGE_TEEN, 0.8, _term("학생", _VOCATIVE_END)),
    (AGE_CHILD, 1.0, _term("꼬마|얘야|아가(?!씨)|애기|아이야", _VOCATIVE_END)),
]
# What the speaker says about themself or their life.
_SELF = [
    (AGE_SENIOR, 1.0, re.compile(r"손주|손자|손녀|늙은 몸|이 나이에|늙어서|할망구")),
    (AGE_TEEN, 0.5, re.compile(r"숙제|교복|시험 기간|담임|학원|중간고사|기말고사")),
    (AGE_YOUNG, 0.4, re.compile(r"(?<![가-힣])(?:선배|후배|동기|신입)(?![가-힣])")),
]
ADDRESS_WINDOW_S = 3.0
# The winning group needs this much vote weight before it is named. One weak text cue (a single
# 0.8 address term) is not enough; two cues for the same group, a strong cue (1.0), a face vote
# (min_frames=5: fewer than 5 single-face frames abstain; at exactly 5 frames, 4 of 5 must agree
# to decide alone because 1.5 * 4/5 = 1.2, while 3 of 5 only reaches 0.9; with 6 or more frames
# about two thirds agreement, 1.5 * share, reaches this bar) or a neural vote with
# confidence >= 0.67 (1.5 * conf) are. Weak cues for different groups do not add up.
MIN_AGE_EVIDENCE = 1.0


def address_votes(segs: list[DialogueSegment], all_dubbed: list[DialogueSegment]) -> list[AgeVote]:
    """Terms the next line (another speaker, within 3 s) uses to address this speaker."""
    ordered = sorted(all_dubbed, key=lambda s: s.start)
    index = {s.id: i for i, s in enumerate(ordered)}
    tally: dict[str, float] = {}
    hits: dict[str, int] = {}
    for seg in segs:
        i = index.get(seg.id)
        if i is None:
            continue
        for nxt in ordered[i + 1 : i + 3]:
            if nxt.speaker == seg.speaker:
                continue
            if nxt.start - seg.end > ADDRESS_WINDOW_S:
                break
            for group, weight, pat in _ADDRESSED:
                if pat.search(nxt.text or ""):
                    tally[group] = tally.get(group, 0.0) + weight
                    hits[group] = hits.get(group, 0) + 1
            break
    return [AgeVote("addressed", g, min(3.0, w), f"{hits[g]} address term(s) from the next speaker") for g, w in tally.items()]


def self_votes(segs: list[DialogueSegment]) -> list[AgeVote]:
    votes: list[AgeVote] = []
    for group, weight, pat in _SELF:
        hits = sum(len(pat.findall(s.text or "")) for s in segs)
        if hits:
            votes.append(AgeVote("self_cue", group, min(2.0, weight * hits), f"{hits} cue(s) in own lines"))
    return votes


def child_rule_vote(segs: list[DialogueSegment]) -> AgeVote | None:
    kids = sum(1 for s in segs if (s.gender or "").lower() == "child")
    if kids and kids >= max(1, len(segs) // 2):
        return AgeVote("voice_child", AGE_CHILD, 2.0, f"{kids}/{len(segs)} lines classed child by pitch/spectrum")
    return None


# --- optional neural / face voters -------------------------------------------------

_WORD_AGES = {
    "twenties": 25, "thirties": 35, "fourties": 45, "forties": 45, "fifties": 55,
    "sixties": 65, "seventies": 75, "eighties": 85, "teens": 16, "teenager": 16,
}


def label_to_group(label: str) -> str:
    """Map a model label such as '20s', 'thirties', 'senior' or '45' to an age group."""
    text = str(label or "").strip().lower()
    if not text:
        return AGE_UNKNOWN
    for word, age in _WORD_AGES.items():
        if word in text:
            return age_to_group(age)
    m = re.search(r"(\d{1,3})", text)
    if m:
        value = float(m.group(1))
        if "s" in text[m.end():m.end() + 2] and value >= 10:
            value += 5  # "20s" -> mid-twenties
        return age_to_group(value)
    if any(w in text for w in ("child", "kid")):
        return AGE_CHILD
    if "teen" in text:
        return AGE_TEEN
    if any(w in text for w in ("senior", "elder", "old")):
        return AGE_SENIOR
    if "young" in text:
        return AGE_YOUNG
    if any(w in text for w in ("adult", "middle")):
        return AGE_ADULT
    return AGE_UNKNOWN


def load_hf_age_classifier(model_id: str, *, device: str = "cpu", cache_dir: str | None = None):
    """Hugging Face audio-classification model with age-like labels; None if unavailable."""
    if not model_id:
        return None
    try:
        from transformers import pipeline
    except Exception as exc:  # noqa: BLE001
        logger.info("Neural age voter off (transformers unavailable: %s)", exc)
        return None
    try:
        pipe = pipeline(
            "audio-classification", model=model_id, device=0 if device == "cuda" else -1,
            model_kwargs={"cache_dir": cache_dir} if cache_dir else {},
        )
    except Exception as exc:  # noqa: BLE001
        logger.info("Neural age voter off (%s)", exc)
        return None

    def classify(audio: np.ndarray) -> dict:
        out: dict[str, float] = {}
        for item in pipe({"array": audio, "sampling_rate": 16000}, top_k=8):
            group = label_to_group(str(item.get("label", "")))
            if group != AGE_UNKNOWN:
                out[group] = out.get(group, 0.0) + float(item["score"])
        return out

    return classify


def make_neural_age_voter(classify, *, max_weight: float = 1.5, min_conf: float = 0.5):
    from autodub.audio.neural_gender import _resample
    from autodub.audio.speaker_evidence import _speaker_audio

    def voter(speaker, segs, mono, sr):
        audio = _speaker_audio(segs, mono, sr, max_s=10.0)
        if audio.size < sr * 1.5:
            return None
        probs = classify(_resample(audio, sr))
        total = sum(probs.values())
        if total <= 0:
            return None
        group, p = max(probs.items(), key=lambda kv: kv[1])
        conf = p / total
        if conf < min_conf:
            return None
        return AgeVote("neural_age", group, round(max_weight * conf, 3), f"p={conf:.2f}")

    voter.is_age_voter = True  # type: ignore[attr-defined]
    return voter


def make_face_age_voter(probe, *, samples_per_speaker: int = 12, max_weight: float = 1.5, min_frames: int = 5):
    """Median face age over single-face frames; ``probe.ages_at(t)`` returns ages of faces at t.

    Samples one midpoint frame per segment (the longest ``samples_per_speaker`` segments).
    Needs ``min_frames=5`` usable single-face frames, so speakers with fewer than
    ``min_frames`` usable segments always abstain. At exactly 5 frames, 4 of 5 must agree
    on the median group for the vote to reach ``MIN_AGE_EVIDENCE`` alone
    (weight is ``max_weight * share``).
    """

    def voter(speaker, segs, mono, sr):
        ages: list[float] = []
        for seg in sorted(segs, key=lambda s: s.duration, reverse=True)[:samples_per_speaker]:
            found = probe.ages_at((seg.start + seg.end) / 2.0)
            if len(found) == 1 and found[0] is not None and float(found[0]) > 0:
                ages.append(float(found[0]))
        if len(ages) < min_frames:
            return None
        median = float(np.median(ages))
        group = age_to_group(median)
        share = sum(1 for a in ages if age_to_group(a) == group) / float(len(ages))
        if share < 0.6:
            return None
        return AgeVote("face_age", group, round(max_weight * share, 3), f"median face age {median:.0f} over {len(ages)} frames")

    voter.is_age_voter = True  # type: ignore[attr-defined]
    voter.close = getattr(probe, "close", lambda: None)  # type: ignore[attr-defined]
    return voter


# --- fusion --------------------------------------------------------------------


def fuse_speaker_age(
    speaker: str,
    segs: list[DialogueSegment],
    all_dubbed: list[DialogueSegment],
    mono: np.ndarray,
    sr: int,
) -> AgeDecision:
    votes: list[AgeVote] = []
    child = child_rule_vote(segs)
    if child:
        votes.append(child)
    votes.extend(address_votes(segs, all_dubbed))
    votes.extend(self_votes(segs))
    for voter in _AGE_VOTERS:
        try:
            extra = voter(speaker, segs, mono, sr)
        except Exception as exc:  # noqa: BLE001 - optional voter must not stop dubbing
            logger.warning("Age voter failed for %s: %s", speaker, exc)
            continue
        if extra is not None:
            votes.append(extra)
    tally: dict[str, float] = {}
    for v in votes:
        if v.group in AGE_GROUPS:
            tally[v.group] = tally.get(v.group, 0.0) + v.weight
    total = sum(tally.values())
    if total <= 0.0:
        return AgeDecision(speaker, AGE_UNKNOWN, 0.0, False, votes)
    ranked = sorted(tally.items(), key=lambda kv: kv[1], reverse=True)
    winner, top = ranked[0]
    if top < MIN_AGE_EVIDENCE:
        return AgeDecision(speaker, AGE_UNKNOWN, 0.0, False, votes)
    runner = ranked[1][1] if len(ranked) > 1 else 0.0
    confidence = top / total
    # Two groups far apart (child vs senior) disagreeing is a real conflict; neighbours are noise.
    far = len(ranked) > 1 and abs(AGE_GROUPS.index(winner) - AGE_GROUPS.index(ranked[1][0])) >= 2
    review = bool(far and runner >= 0.8 and confidence < 0.8)
    return AgeDecision(speaker, winner, round(confidence, 3), review, votes)


def fuse_all_ages(
    groups: dict[str, list[DialogueSegment]], mono: np.ndarray, sr: int
) -> dict[str, AgeDecision]:
    all_dubbed = [s for segs in groups.values() for s in segs]
    decisions: dict[str, AgeDecision] = {}
    for speaker, segs in groups.items():
        decision = fuse_speaker_age(speaker, segs, all_dubbed, mono, sr)
        decisions[speaker] = decision
        for seg in segs:
            seg.age_group = decision.group
        if decision.review:
            logger.warning("Age review needed for %s: %s votes=%s", speaker, decision.group,
                           [(v.name, v.group, round(v.weight, 2)) for v in decision.votes])
        else:
            logger.info("Age fusion %s -> %s (confidence %.2f)", speaker, decision.group, decision.confidence)
    return decisions
