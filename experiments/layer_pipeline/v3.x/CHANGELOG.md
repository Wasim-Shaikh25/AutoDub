
## v3.5.3-dev (Dec 30 2026, WIP, not GPU-verified)
- Per-character stems (extract, analyse individually, dub per character, stack with BG).
- BG filter: re-transcribe at 16 kHz, drop duplicates/garbage; nonverbal (scream/laugh) kept as original audio.
- Level target = source level (no -19.5 floor).
- SenseVoice ban_emo_unk; no angry->happy flip.
- Name map + meaning gate.
- --voice-source dataset_or_clone (default) with fallbacks; synthetic only via flag.
