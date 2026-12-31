# v3.x/_shared

Modules that were byte-for-byte identical between the `v3.5.3` (M) line and the
`v3.5.3-dev/code` (D) line, and are now maintained in exactly one place. This closes
ISSUES.md items **#88** and **#89**: before this consolidation, each file below was hand-kept
in sync across two directories, which already caused one real bug (a 4-bit Qwen quantization
change had to be manually re-applied in both copies because nobody realized both existed).

## Files here

- `baseline_compat.py`
- `char_stems.py`
- `compare_timing_report.py`
- `emotion_speaker_detectors.py`
- `pipeline_ledger.py`
- `voice_fingerprint_gate.py`
- `voice_reference_fallback.py`

Each was diffed byte-for-byte against its former sibling copy before being moved here; none had
a hidden whitespace-only or single-constant difference (see `VERSIONS.md` for the full
file-by-file table).

## How these are imported

These modules are imported with flat `import x` / `from x import y` statements, exactly as
before. Every entry point and standalone script that needs them now also does:

```python
sys.path.insert(0, str(<path to this directory>))
```

alongside its existing `sys.path.insert(0, str(<its own directory>))`. See:

- `pipeline/layer_pipeline/v3.x/v3.5.3/layer_dub_pipeline.py`
- `pipeline/layer_pipeline/v3.x/v3.5.3-dev/code/layer_dub_pipeline.py`
- `pipeline/layer_pipeline/v3.x/v3.5.3-dev/analyse_lines.py`, `analyse_lines_extended.py`,
  `check_bg0004.py`, `dry_run.py`, `proto_char_stems.py`, `build_voice_refs.py`
- `pipeline/layer_pipeline/v3.x/v3.5.3/conftest.py` and
  `pipeline/layer_pipeline/v3.x/v3.5.3-dev/code/conftest.py` (for pytest-collected tests that
  import these modules directly, e.g. `test_v353_voice_order.py`)
- `pipeline/layer_pipeline/v3.x/v3.6/test_char_stems_additive_v36.py`

Two of these modules (`char_stems.py` and `voice_reference_fallback.py`) themselves do
`import multi_character_fixes as fx`. `multi_character_fixes.py` is a genuinely diverged file
(see `pipeline/layer_pipeline/v3.x/v3.5.3/multi_character_fixes.py` and
`pipeline/layer_pipeline/v3.x/v3.5.3-dev/code/multi_character_fixes.py`) and is **not** shared:
each caller's own directory stays on `sys.path` too, so this resolves to that line's own
`multi_character_fixes.py` at import time — the M line gets the M copy, the D line gets the D
copy, unchanged from before.

## GPU-workspace deployment scripts (not fixed up here)

`poc_emotion_speaker_detectors.py`, `run_background_speech_test.py` and `run_ablation_ladder.py`
in `v3.5.3/` hardcode a `/workspace/layer_test_v35` path and are only ever run after the pipeline
files are manually copied onto a RunPod GPU pod (see `feedback_runpod_file_transfer.md`). They
are out of scope for this consolidation: whoever bundles files for a GPU run must now also copy
`pipeline/layer_pipeline/v3.x/_shared/*.py` into that workspace alongside the usual files.

## What was deliberately NOT moved here despite being byte-identical

- `preflight_check.py` — identical in content, but each copy uses
  `HERE = Path(__file__).resolve().parent` to find sibling `.py` files, a `runtime_v353.json`
  config file, and output/report paths *relative to its own directory*. Moving it would silently
  change which directory it inspects and writes to. Kept duplicated in both
  `v3.5.3/preflight_check.py` and `v3.5.3-dev/code/preflight_check.py`.
- `test_nonverbal_classifier.py` — identical in content, but imports `multi_character_fixes`
  (a genuinely diverged, per-line module) and is pytest-collected directly from each line's own
  directory. Consolidating it to one physical file would mean it only ever tests one line's
  `multi_character_fixes.py` (whichever directory happens to win on `sys.path`), silently
  dropping per-line test coverage. Kept duplicated in both
  `v3.5.3/test_nonverbal_classifier.py` and `v3.5.3-dev/code/test_nonverbal_classifier.py`.
