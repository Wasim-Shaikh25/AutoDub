# Experimental layer pipeline (v3.0 to v3.5)

Version history of the experimental layer dubbing pipeline. It is kept apart from the
product code on `main` and from PR #32 (`cursor/layering-pipeline-b017`).

```
experiments/layer_pipeline/
  CHANGELOG.md      what changed in each version
  scorers/          compare_layers_v4.py (v4 comparator, added with v3.1)
  v3.0/ ... v3.5/   one folder per version: code, launch/run/terminate scripts, small reports
```

Check out one version with its tag:

```bash
git checkout exp-v3.2          # or exp-v3.0 ... exp-v3.5
git log --oneline experiments/layer-pipeline
```

## What is not in git
Audio and video outputs (`*.wav`, `*.mp4`), the anchor voice cache (`anchors_v35_cache/*.wav`, `anchors_v35_cache.tar.gz`),
run logs, `__pycache__`, and `ssh_info_v35.json` (pod SSH address) are left out. The input clips
(`new_clip_2m09s.wav`, `clip3`) and the Demucs stems are not committed either. Put them back next to the
scripts before re-running. The v3.2 reference outputs (`v3.2/out/no_vocals.wav`, dubbed wavs) are needed by
`test_v32_baseline_parity.py`.

## Secrets
The launch, deploy and terminate scripts read the RunPod key from the environment:
`export RUNPOD_API_KEY=...`. They use the SSH key at `/home/box/.ssh/id_ed25519`. No key values are stored here.

## Running a version
The scripts were written for the box layout `/workspace/autodub-k2/user_5min/layer_test/runpod_layer_vXX/`
and a pod layout `/workspace/layer_test_vXX/`. They contain those absolute paths, so either recreate that
layout or adjust the paths.

| Version | Pipeline | Runner on the box | Start script on the pod |
|---|---|---|---|
| v3.0 | `v3.0/layer_dub_v3.py <work_dir>` | `v3.0/run_on_pod.py` (launch, 15-min watchdog, run, download, terminate) | none |
| v3.1 | `v3.1/layer_dub_v31.py <work_dir>` | `v3.1/run_v31_on_pod.py` | `v3.1/start_v31.sh` |
| v3.2 | `v3.2/layer_dub_v32.py <work_dir>` | `v3.2/run_v32_on_pod.py` | `v3.2/start_v32.sh` |
| v3.3 | `v3.3/layer_dub_v33.py <work_dir> --wav ... [--dialogues ...] --out-prefix ... [--benchmark-tts]` | `v3.3/run_v33_on_pod.py`, `v3.3/run_v33_clip3_on_pod.py` | `v3.3/start_v33.sh`, `v3.3/start_v33_clip3.sh` |
| v3.4 | `v3.4/layer_dub_v34.py <work_dir> --wav ... [--dialogues ...] --out-prefix ... --tts-model ChatterboxTTS` | `v3.4/run_v34_on_existing_pod.py` | `v3.4/start_v34_dual.sh` |
| v3.5 | `v3.5/layer_dub_v35.py <work_dir> --wav ... [options]` | `v3.5/deploy_v35.py`, `v3.5/launch_v35.py`, `v3.5/deploy_poc.py` | `v3.5/start_v35_remote.sh`, `v3.5/start_v35_fixed_remote.sh` |

Omit `--dialogues` to run in no-subtitle mode (clip3). Each version has a `terminate*.py` script and a `watchdog*.sh`
that stop the pod.

### v3.5 options
```bash
cd experiments/layer_pipeline/v3.5
# v3.5 default behaviour, 4 threads
python3 layer_dub_v35.py <work_dir> --wav new_clip_2m09s.wav --dialogues ../v3.0/dialogues_merged.json \
    --out-prefix v35_2m09s_t4 --threads 4 --anchor-dir anchors_v35_cache --show-dataset show_ds

# reproduce v3.2 through the v3.5 architecture
python3 layer_dub_v35.py <work_dir> --wav new_clip_2m09s.wav --dialogues ../v3.0/dialogues_merged.json \
    --out-prefix v35_baseline32 --baseline v3.2
```
Each v3.3 to v3.5 improvement can be switched on or off on top of the baseline:
`--snap-mode`, `--scoring-mode`, `--emotion-controls/--no-emotion-controls`, `--voice-lock/--no-voice-lock`,
`--natural-pause/--no-natural-pause`, `--strict-name-probe/--no-strict-name-probe`, `--debias-valence`,
`--discover-bg-speech/--no-bg-speech`, `--preserve-nonverbals/--no-nonverbals`, `--max-tts-calls`,
`--threads`, `--section-target-s`, `--hybrid-tts`, `--source-lang`, `--target-lang`.

Golden parity test (fails if v3.5 can no longer reproduce v3.2):
```bash
python3 test_v32_baseline_parity.py
```

Speed proofs of concept: `poc_exp1_exp3.py`, `poc_exp1c_exp3.py`, `poc_exp1_cudagraph.py`, `poc_exp2_exp4.py`,
`poc_exp2_exp4_fast.py`, run through `run_poc_phase1.py` / `run_poc3.py`. The plan is in `SPEED_RESEARCH.md`.
Identity checks: `wavlm_identity_check.py`, `local_task1_all.py`, `local_final_checks.py`.

## Scorers
- **v4 comparator** `scorers/compare_layers_v4.py`: strict and core pass counts, back-ASR, leaks.
  ```bash
  python3 scorers/compare_layers_v4.py --orig-wav <orig.wav> --dub-wav <layered_dub.wav> \
      --dub-fg-wav <dubbed_fg_vocals.wav> --sync-report <layered_sync_report.json> --out-dir <dir>
  ```

- **Metadata comparators** (Korean vs English per-line metadata, CSV + TXT):
  - `v3.1/compare_metadata.py`, `v3.2/compare_metadata.py` (also copied to `v3.3/` and `v3.4/`): `--versions v3 v4 ...`, with paths inside the script.
  - `v3.3/compare_metadata_v33.py` (also in `v3.4/` and `v3.5/`) and `v3.5/compare_metadata_v35.py`:
    ```bash
    python3 compare_metadata_v35.py --label <label> --orig-wav <orig.wav> --no-vocals <no_vocals.wav> \
        --dub-mix <layered_dub.wav> --dub-fg <dubbed_fg_vocals.wav> --report-json <layered_sync_report.json> \
        --out-csv <out.csv> --out-txt <out.txt>
    ```
- **Same ruler** `v3.5/same_ruler_v32_v35.py`: scores v3.2 and v3.5 with the same scorers. It expects the original
  box folders (`runpod_layer_v32`, `runpod_layer_v35`, `runpod_layer_v4`), so map them to `v3.2/`, `v3.5/` and `scorers/`.

Different scorers give different strict counts. Compare versions only under the same scorer
(see `v3.5/out/same_ruler/`).
