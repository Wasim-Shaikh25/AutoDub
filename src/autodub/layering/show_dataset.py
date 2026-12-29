"""Persistent per-show reference dataset.

Layout (schema_version 1)::

    shows/<show_id>/
      manifest.json       show id, languages, schema version, thresholds
      characters.json     character registry (voice lock)
      glossary.json       names/terms with target spellings and TTS respellings
      translations.jsonl  source text + final translation per line
      rewrites.jsonl      rewrite change notes
      notes.jsonl         human notes
      lines.jsonl         per-line metadata archive
      events.jsonl        match / register / merge / split decisions
      samples/            reference vocal clips
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from autodub.layering.dsp import cosine
from autodub.layering.voice import CharacterVoice

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MATCH_THRESHOLD = 0.82
AMBIGUOUS_THRESHOLD = 0.70
MERGE_THRESHOLD = 0.94
F0_MATCH_GAP_HZ = 40.0
F0_COMPARE_GAP_HZ = 40.0
_SHOW_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sanitize_show_id(show_id: str) -> str:
    raw = (show_id or "").strip() or "default"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-._") or "default"
    if not _SHOW_ID_RE.match(cleaned):
        raise ValueError(f"Invalid show id: {show_id!r}")
    return cleaned


class ShowDataset:
    """Read/write the versioned JSON/JSONL files for one show."""

    def __init__(self, root: Path, show_id: str) -> None:
        self.show_id = sanitize_show_id(show_id)
        self.root = Path(root) / self.show_id
        self.samples_dir = self.root / "samples"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def characters_path(self) -> Path:
        return self.root / "characters.json"

    @property
    def glossary_path(self) -> Path:
        return self.root / "glossary.json"

    def ensure(self, *, source_lang: str = "", target_lang: str = "") -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        if not self.manifest_path.exists():
            self._write_json(
                self.manifest_path,
                {
                    "schema_version": SCHEMA_VERSION,
                    "show_id": self.show_id,
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    "match_threshold": MATCH_THRESHOLD,
                    "ambiguous_threshold": AMBIGUOUS_THRESHOLD,
                    "merge_threshold": MERGE_THRESHOLD,
                    "created_at": utc_now(),
                    "updated_at": utc_now(),
                },
            )
        if not self.characters_path.exists():
            self.save_characters([])
        if not self.glossary_path.exists():
            self.save_glossary([])

    def load_characters(self) -> list[dict]:
        data = self._read_json(self.characters_path, {"schema_version": SCHEMA_VERSION, "characters": []})
        return list(data.get("characters") or [])

    def save_characters(self, characters: list[dict]) -> None:
        self._write_json(
            self.characters_path,
            {"schema_version": SCHEMA_VERSION, "show_id": self.show_id, "characters": characters},
        )
        self._touch_manifest()

    def load_glossary(self) -> list[dict]:
        data = self._read_json(self.glossary_path, {"schema_version": SCHEMA_VERSION, "terms": []})
        terms = data.get("terms")
        if isinstance(terms, list):
            return [dict(t) for t in terms if isinstance(t, dict)]
        # Accept a legacy {source: target} object.
        if isinstance(data, dict):
            return [
                {"source": str(k), "target": str(v), "tts_respelling": str(v), "kind": "term"}
                for k, v in data.items()
                if k not in {"schema_version", "show_id", "terms"}
            ]
        return []

    def save_glossary(self, terms: list[dict]) -> None:
        self._write_json(
            self.glossary_path,
            {"schema_version": SCHEMA_VERSION, "show_id": self.show_id, "terms": terms},
        )
        self._touch_manifest()

    def glossary_map(self) -> dict[str, str]:
        return {str(t.get("source") or ""): str(t.get("target") or "") for t in self.load_glossary() if t.get("source")}

    def append_jsonl(self, name: str, rows: list[dict]) -> Path:
        path = self.root / name
        self.root.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            for row in rows:
                payload = dict(row)
                payload.setdefault("schema_version", SCHEMA_VERSION)
                payload.setdefault("show_id", self.show_id)
                payload.setdefault("recorded_at", utc_now())
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._touch_manifest()
        return path

    def read_jsonl(self, name: str) -> list[dict]:
        path = self.root / name
        if not path.exists():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def add_human_note(self, text: str, *, episode_id: str = "", author: str = "") -> dict:
        row = {"episode_id": episode_id, "author": author, "text": text}
        self.append_jsonl("notes.jsonl", [row])
        return row

    def log_event(self, kind: str, **fields) -> None:
        self.append_jsonl("events.jsonl", [{"kind": kind, **fields}])
        logger.info("show %s %s %s", self.show_id, kind, fields)

    def _touch_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        data = self._read_json(self.manifest_path, {})
        data["updated_at"] = utc_now()
        data["schema_version"] = SCHEMA_VERSION
        self._write_json(self.manifest_path, data)

    def _read_json(self, path: Path, default: dict) -> dict:
        if not path.exists():
            return dict(default)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return dict(default)
        return data if isinstance(data, dict) else dict(default)

    def _write_json(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def character_record_from_voice(ch: CharacterVoice, *, episode_id: str, sample_paths: list[str] | None = None) -> dict:
    return {
        "id": ch.character_id,
        "display_name": getattr(ch, "display_name", "") or "",
        "embedding_centroid": list(ch.embedding or []),
        "embeddings": [list(ch.embedding or [])] if ch.embedding else [],
        "gender": ch.gender,
        "age": ch.age,
        "gender_evidence": {"f0_hz": ch.f0_hz, "gender": ch.gender},
        "age_evidence": {"f0_hz": ch.f0_hz, "age": ch.age},
        "f0_hz": ch.f0_hz,
        "anchor_voice": ch.anchor_voice,
        "anchor_path": ch.anchor_path,
        "locked": bool(ch.locked),
        "sample_paths": list(sample_paths or []),
        "first_seen_episode": episode_id,
        "first_seen_line_ids": list(ch.line_ids),
        "line_ids": list(ch.line_ids),
    }


def match_characters_to_registry(
    characters: list[CharacterVoice],
    registry: list[dict],
    dataset: ShowDataset,
    *,
    episode_id: str,
) -> list[CharacterVoice]:
    """Match episode characters against the show registry before registering anyone new."""
    used_registry: set[str] = set()
    remapped: list[CharacterVoice] = []
    for ch in characters:
        best = None
        best_sim = -1.0
        vec = np.asarray(ch.embedding or [], dtype=np.float32)
        for row in registry:
            rid = str(row.get("id") or "")
            if not rid or rid in used_registry:
                continue
            if row.get("gender") in {"M", "F"} and ch.gender in {"M", "F"} and row.get("gender") != ch.gender:
                continue
            f0_gap = abs(float(row.get("f0_hz") or 0.0) - float(ch.f0_hz or 0.0))
            # Gender is a hard constraint. F0 may drift between episodes of the same speaker.
            if f0_gap > 70.0:
                continue
            ref = np.asarray(row.get("embedding_centroid") or [], dtype=np.float32)
            if vec.size == 0 or ref.size == 0 or vec.size != ref.size:
                sim = 0.0
            else:
                sim = cosine(vec, ref)
            if sim > best_sim:
                best_sim = sim
                best = row
        if best is not None and best_sim >= MATCH_THRESHOLD:
            rid = str(best["id"])
            used_registry.add(rid)
            dataset.log_event(
                "match",
                episode_id=episode_id,
                character_id=rid,
                episode_character=ch.character_id,
                similarity=round(best_sim, 4),
                threshold=MATCH_THRESHOLD,
            )
            ch.character_id = rid
            if best.get("locked") or best.get("anchor_voice"):
                ch.anchor_voice = best.get("anchor_voice") or ch.anchor_voice
                ch.anchor_path = best.get("anchor_path") or ch.anchor_path
                ch.locked = bool(best.get("locked"))
            if best.get("gender"):
                ch.gender = best["gender"]
            if best.get("age"):
                ch.age = best["age"]
            remapped.append(ch)
            continue
        if best is not None and best_sim >= AMBIGUOUS_THRESHOLD:
            dataset.log_event(
                "ambiguous_match_rejected",
                episode_id=episode_id,
                episode_character=ch.character_id,
                candidate_id=best.get("id"),
                similarity=round(best_sim, 4),
                match_threshold=MATCH_THRESHOLD,
                ambiguous_threshold=AMBIGUOUS_THRESHOLD,
            )
        remapped.append(ch)
    return remapped


def register_new_characters(
    characters: list[CharacterVoice],
    registry: list[dict],
    dataset: ShowDataset,
    *,
    episode_id: str,
) -> list[dict]:
    """Keep matched registry rows and append newly seen characters."""
    by_id = {str(row.get("id")): dict(row) for row in registry}
    known_ids = set(by_id)
    next_idx = 0
    for row in registry:
        match = re.match(r"CHAR_(\d+)$", str(row.get("id") or ""))
        if match:
            next_idx = max(next_idx, int(match.group(1)) + 1)

    for ch in characters:
        if ch.character_id in by_id:
            prev = by_id[ch.character_id]
            prev["embedding_centroid"] = _blend_centroid(prev.get("embedding_centroid") or [], ch.embedding)
            prev.setdefault("embeddings", []).append(list(ch.embedding or []))
            prev["line_ids"] = sorted(set(list(prev.get("line_ids") or []) + list(ch.line_ids)))
            # A matched character keeps the voice already saved for the show.
            if not prev.get("anchor_voice") and ch.anchor_voice:
                prev["anchor_voice"] = ch.anchor_voice
            if not prev.get("anchor_path") and ch.anchor_path:
                prev["anchor_path"] = ch.anchor_path
            if prev.get("gender") and ch.gender and prev.get("gender") != ch.gender:
                ch.gender = prev["gender"]
            prev["locked"] = bool(prev.get("locked") or ch.locked)
            by_id[ch.character_id] = prev
            continue
        # Allocate a stable id that does not collide with the registry.
        if not re.match(r"CHAR_\d+$", ch.character_id) or ch.character_id in known_ids:
            ch.character_id = f"CHAR_{next_idx:02d}"
            next_idx += 1
        known_ids.add(ch.character_id)
        record = character_record_from_voice(ch, episode_id=episode_id)
        by_id[ch.character_id] = record
        dataset.log_event(
            "register",
            episode_id=episode_id,
            character_id=ch.character_id,
            gender=ch.gender,
            age=ch.age,
            f0_hz=ch.f0_hz,
        )
    updated = list(by_id.values())
    _log_merge_candidates(updated, dataset, episode_id=episode_id)
    return updated


def apply_registry_ids_to_lines(lines, id_map: dict[str, str]) -> None:
    """Rewrite line.speaker after characters were remapped onto registry ids."""
    for line in lines:
        if line.speaker in id_map:
            line.speaker = id_map[line.speaker]


def upsert_glossary_terms(dataset: ShowDataset, terms: list[dict]) -> list[dict]:
    existing = {(t.get("source") or "").strip(): dict(t) for t in dataset.load_glossary() if t.get("source")}
    for term in terms:
        source = str(term.get("source") or "").strip()
        if not source:
            continue
        prev = existing.get(source)
        if prev:
            # Keep the first fixed spelling. Later episodes must stay consistent.
            continue
        target = str(term.get("target") or source)
        existing[source] = {
            "source": source,
            "target": target,
            "tts_respelling": str(term.get("tts_respelling") or target.replace("-", " ")),
            "kind": str(term.get("kind") or "name"),
        }
    saved = list(existing.values())
    dataset.save_glossary(saved)
    return saved


def apply_glossary(text: str, terms: list[dict]) -> str:
    out = text or ""
    for term in terms:
        source = str(term.get("source") or "")
        target = str(term.get("target") or "")
        if source and target and source in out:
            out = out.replace(source, target)
    return out


def apply_tts_respelling(text: str, terms: list[dict]) -> str:
    out = text or ""
    for term in terms:
        target = str(term.get("target") or "")
        spoken = str(term.get("tts_respelling") or target)
        if target and spoken and target in out:
            out = out.replace(target, spoken)
    return out


def glossary_consistency_flags(source_text: str, target_text: str, heard: str, terms: list[dict]) -> list[str]:
    flags = []
    src = source_text or ""
    tgt = target_text or ""
    hyp = (heard or "").lower()
    for term in terms:
        source = str(term.get("source") or "")
        target = str(term.get("target") or "")
        spoken = str(term.get("tts_respelling") or target)
        if source and source in src and target and target not in tgt:
            flags.append("glossary_mismatch")
        token = re.sub(r"[-\s]+", " ", (spoken or target).lower())
        if target and target.lower() in tgt.lower() and hyp and token and token not in re.sub(r"[-\s]+", " ", hyp):
            flags.append("glossary_pronunciation")
    return flags


def crosscheck_against_archive(
    *,
    character_id: str,
    anchor_voice: str,
    dub_f0: float | None,
    registry: list[dict],
    prior_lines: list[dict],
) -> list[str]:
    flags = []
    row = next((r for r in registry if str(r.get("id")) == character_id), None)
    if row:
        locked_voice = str(row.get("anchor_voice") or "")
        if locked_voice and anchor_voice and locked_voice != anchor_voice:
            flags.append("voice_drift")
        ref_f0 = row.get("f0_hz")
        if ref_f0 and dub_f0 and abs(float(dub_f0) - float(ref_f0)) > F0_COMPARE_GAP_HZ:
            flags.append("f0_drift")
    same = [ln for ln in prior_lines if str(ln.get("character_id") or "") == character_id]
    if same and anchor_voice:
        voices = {str(ln.get("anchor_voice") or "") for ln in same if ln.get("anchor_voice")}
        if voices and anchor_voice not in voices:
            flags.append("voice_drift")
    return flags


def _blend_centroid(prev: list[float], new: list[float]) -> list[float]:
    if not prev:
        return list(new or [])
    if not new or len(prev) != len(new):
        return list(prev)
    a = np.asarray(prev, dtype=np.float32)
    b = np.asarray(new, dtype=np.float32)
    mixed = 0.7 * a + 0.3 * b
    norm = float(np.linalg.norm(mixed) + 1e-9)
    return (mixed / norm).astype(float).tolist()


def _log_merge_candidates(registry: list[dict], dataset: ShowDataset, *, episode_id: str) -> None:
    """Log merge candidates. Auto-merge only when both characters are unlocked."""
    for i, left in enumerate(registry):
        for right in registry[i + 1 :]:
            if left.get("gender") and right.get("gender") and left.get("gender") != right.get("gender"):
                continue
            a = np.asarray(left.get("embedding_centroid") or [], dtype=np.float32)
            b = np.asarray(right.get("embedding_centroid") or [], dtype=np.float32)
            if a.size == 0 or b.size == 0 or a.size != b.size:
                continue
            sim = cosine(a, b)
            f0_gap = abs(float(left.get("f0_hz") or 0.0) - float(right.get("f0_hz") or 0.0))
            if sim < MERGE_THRESHOLD or f0_gap > 25.0:
                continue
            safe = (not left.get("locked")) and (not right.get("locked"))
            dataset.log_event(
                "merge_candidate" if not safe else "merge_safe_logged",
                episode_id=episode_id,
                left=left.get("id"),
                right=right.get("id"),
                similarity=round(sim, 4),
                auto_merged=False,
                reason="locked characters are never auto-merged" if not safe else "logged for review; voices stay distinct until a human merge",
            )
