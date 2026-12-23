# AutoDub Architecture Review

**Repository:** AutoDub  
**Commit:** `main @ 2c09c80` (`2c09c80be893c63bc831e04dd938f1fe085f99f2`) — *Add TTS runaway guards, mix balance, and QA auto-repair (#7)*  
**Scope:** Application source, server/Web UI, Docker/CI/RunPod, pipeline stages, tests, and docs.

This review describes the tree at `2c09c80`, before the Batch A remediations.

---

## Executive summary

AutoDub is a seven-stage dubbing pipeline (extract → transcribe → speakers → translate → synthesize/sync → assemble → optional lip-sync) with checkpointing, VRAM-aware TTS/lip-sync worker pools, rewrite-first sync, three-layer mixing, bleed suppression, and QA auto-repair. The design matches the production requirements for natural timing, emotional cloning, BGM retention, and optional lip-sync.

At commit `2c09c80`, **production deployment and the Web UI are not safe to expose** without fixes: secrets are persisted and returned via the job API, untrusted users can steer the server’s LLM credentials to arbitrary URLs, API token auth cannot work from the browser, XSS is possible in the UI, and RunPod/Docker paths can claim “models ready” or default lip-sync on when weights or intent say otherwise. **CI publishes GPU images without running `pytest`**.

Batch B (pipeline/audio) is comparatively mature in code and tests. Batch A (server, config, Docker, CI, docs) should be fixed before any shared or internet-facing RunPod deployment.

---

## 1. BLOCKER issues

### Security, server, and Web UI

**B1. LLM API keys stored in job config and returned by the API**  
Submitted keys and server-side fallbacks are written into `job.config`, persisted to disk, and exposed on every job read/list/event.

- `src/autodub/server/app.py` L152–182 copies `llm_api_key or settings.llm_api_key` into job config.
- `src/autodub/server/jobs.py` L31–34 persists `job.to_dict()` to `job.json`.
- `src/autodub/models.py` `JobRecord.to_dict()` returns the full config, including secrets.

**Risk:** Disk leaks, log scraping, and any client with API access can harvest `OPENAI_API_KEY` / `AUTODUB_LLM_API_KEY`.

**B2. SSRF and server API-key exfiltration via attacker-controlled `llm_base_url`**  
An empty form key is replaced with the server’s configured key; the remote translator then sends `Authorization: Bearer …` to whatever URL was supplied (`src/autodub/translate/llm.py`).

**Risk:** Metadata SSRF or intentional exfiltration of the server LLM key to an attacker endpoint.

**B3. `AUTODUB_API_TOKEN` cannot protect the Web UI**  
Protected routes require `Authorization: Bearer <token>`, but the SPA never sends it. `EventSource`, `<video src>`, `<audio src>`, and download links cannot set custom headers.

**Risk:** With a token set, the UI breaks (401 on jobs/browse/SSE/downloads). With no token, the service is wide open on the pod port.

**B4. DOM XSS via `innerHTML`**  
Untrusted media names and server-driven `job.message` / `job.status` are injected without escaping (`src/autodub/server/static/app.js` L50 and L153). Audit rows escape `<` only.

**Risk:** Stored/reflected XSS if filenames or pipeline messages contain HTML.

**B5. Re-queued jobs after restart are never executed**  
`running` becomes `queued` on load (`jobs.py` L41–44), but nothing calls `_executor.submit` again.

**Risk:** Jobs appear queued forever after `serve` restart or crash.

### Config / CLI / validation

**B6. `use_line_emotion_ref` default mismatch**  
Server form default is `False` (`app.py` L105); `Settings` default is `True`; the HTML checkbox is checked. API clients that omit the field silently disable per-line emotion/prosody reference.

**B7. Job settings applied via unvalidated `Settings.model_copy(update=…)`**  
`get_settings` (`config.py` L160–175) and `jobs.py` L94 merge overrides without `model_validate`. Invalid `tts`, `translator`, `lipsync`, or `sync_mode` can propagate into the pipeline.

**B8. CLI `batch` missing parity with `dub` / Web UI**  
`batch` (`cli.py` L188–249) omits `--audio-only`, `--words-per-second`, `--loudness-mode`, `--subtitle-first`, `--cinema-blend`, and `--preserve-ambient-bed`.

**B9. Whole upload buffered in RAM**  
`await video.read()` / `await subtitle.read()` load the entire file with no streaming (`app.py` L130, L149).

**Risk:** OOM on multi-GB episodes.

### Docker, CI, dependencies, RunPod

**B10. Dockerfile copies `src/` before `pip install`**  
Any source edit invalidates the heavy GPU dependency layer (`Dockerfile` L32–39).

**B11. Torch / NumPy / Transformers / Chatterbox / WhisperX conflict**  
The image starts from RunPod PyTorch 2.4, `pyproject.toml` allows unpinned `torch>=2.2`, `numpy>=1.26`, `transformers>=4.41`, and `chatterbox-tts>=0.1`. Latest WhisperX wants `torch~=2.8.0` and `numpy>=2.1`, while Chatterbox 0.1.7 pins `torch==2.6.0`, `numpy<2`, `transformers==5.2.0`, and `diffusers==0.29.0`. Unpinned installs can download torch three times (2.4.1 → 2.6.0 → 2.8.0).

**B12. WhisperX optional install failure is swallowed**  
`Dockerfile` L42: `(python -m pip install ".[whisperx]" || echo "whisperx optional install skipped")`. The smoke test never imports WhisperX.

**B13. `docker-publish.yml` pushes images without `pytest`**  
The workflow builds and publishes on `main` only. Pull requests are untested, so broken code can publish `:latest`.

**B14. CLI test asserts truncated `--lipsync-batch-s`**  
`tests/test_cli.py` checks a Rich-truncated prefix rather than `--lipsync-batch-size`.

**B15. `runpod_start.sh` defaults lip-sync to MuseTalk and marks cache ready even if download fails**  
L12 defaults `AUTODUB_LIPSYNC` to `musetalk`. L31–32 swallow download failure and still `touch` `.autodub_cache_ready`. This contradicts Dockerfile/compose `AUTODUB_LIPSYNC=none` and the “lip-sync off by default” requirement.

**B16. `batch.ensure_model_cache` writes `.autodub_cache_ready` without downloading**  
`src/autodub/batch.py` L34–37 writes the marker if it is missing. Season batch can assume weights exist when they do not. *(Batch B file.)*

**B17. `docker-compose.yml` build args are not implemented in the Dockerfile**  
Compose passes `INSTALL_INDEXTTS` and `INSTALL_MUSETALK`; the Dockerfile defines no matching `ARG`. `RUNPOD.md` documents `--build-arg INSTALL_INDEXTTS=true` with no effect.

### Additional blockers found outside the original 17

**B18. Chatterbox failure silently falls back to Edge-TTS** (`src/autodub/tts/factory.py`). GPU pods with a failed Chatterbox install can emit non-cloning cloud TTS. *(Batch B.)*

**B19. Stage 1 Demucs loads the full episode waveform into memory/GPU** (`src/autodub/stages/extract.py`). 60-minute episodes can exhaust host RAM. *(Batch B.)*

**B20. GPU chunk parallelism is disabled except for the stub backend** (`src/autodub/chunks.py`). *(Batch B.)*

**B21. Unauthenticated `/api/health` exposes filesystem layout** (`media_root`). Pairs with an open job API when `AUTODUB_API_TOKEN` is unset.

---

## 2. Layer-by-layer findings (MEDIUM / MINOR)

### Config / CLI

| Sev | Finding | Location |
|-----|---------|----------|
| **M** | Package name `auto-dub` vs product “AutoDub” | `pyproject.toml`, README |
| **M** | README says MuseTalk lip-sync on by default; CLI `--lip-sync` default is false | `README.md`, `cli.py` |
| **M** | `RUNPOD.md` advertised default MuseTalk vs `AUTODUB_LIPSYNC=none` in compose/Dockerfile | `RUNPOD.md` |
| **M** | `sync_mode` / `loudness_mode` accepted as raw `str` on CLI until Settings validation | `cli.py` |
| **M** | Server omitted `preserve_ambient_bed`, `loudness_mode`, `words_per_second` | `app.py` |
| **n** | `words_per_second`, `allow_hard_stretch`, QA flags not on Web UI | parity gap |
| **n** | `test_batch_help` truncated flag assertion | `tests/test_cli.py` |

### Server / Web UI

| Sev | Finding | Location |
|-----|---------|----------|
| **M** | No upload size limit; uploads unbounded even though the worker pool is serial | `app.py`, `jobs.py` |
| **M** | Download/video/audio URLs omit token; browser media tags cannot send `Authorization` | `app.js` |
| **M** | `preserve_bg_vocals` checkbox not normalized in JS; unchecked may omit the field and keep the server default `True` | `index.html`, `app.js` |
| **M** | Upload filenames were not explicitly sanitized beyond `Path.name` | `app.py` |
| **n** | `GET /` is unauthenticated and always serves the UI | `app.py` |
| **n** | Job list polls every 4s without backoff | `app.js` |

### Docker / CI / RunPod

| Sev | Finding | Location |
|-----|---------|----------|
| **M** | No GitHub Actions workflow ran `pytest` | `.github/workflows/` |
| **M** | `faster-whisper` capped `<1.3` vs later WhisperX pins | `pyproject.toml` |
| **M** | MuseTalk subprocess may exit 0 without output | `lipsync/musetalk.py` |
| **M** | `download_models.sh` skipped Demucs cache failures | `scripts/download_models.sh` |
| **n** | Image CMD remains RunPod `/start.sh`, not `autodub serve` | expected for SSH templates |
| **n** | Isolated MuseTalk venv keeps torch 2.0.1 / numpy 1.23.5 by design | `Dockerfile` |

### Extract / ASR / diarize

| Sev | Finding | Location |
|-----|---------|----------|
| **M** | Demucs failure falls back to an unseparated stub mix | `stages/extract.py` |
| **M** | faster-whisper path assigns all speakers `SPEAKER_00` until acoustic fallback | `stages/transcribe.py` |
| **M** | WhisperX failure is warning-only; no metric surfaced to UI/QA | `stages/transcribe.py` |
| **n** | Stub ASR emits hardcoded Korean phrases | test-only |
| **n** | Distinct speakers may overlap in natural mode | `sync/engine.py` |

### Translate

| Sev | Finding | Location |
|-----|---------|----------|
| **M** | No URL allowlist/blocklist for remote LLM endpoints | `translate/llm.py` |
| **M** | Local 4-bit load can fall back to dense FP16 on GPU | `translate/local_llm.py` |
| **n** | NLLB stub only when `backend==stub` after exception | `translate/factory.py` |

### TTS / sync

| Sev | Finding | Location |
|-----|---------|----------|
| **M** | `smooth_stretch_max` / `cautious_stretch_max` were in the jobs whitelist but not the Web form | `jobs.py` |
| **n** | Edge-TTS remains in core dependencies as an explicit backend | `pyproject.toml` |
| **n** | TTS worker preload warnings only | `tts/parallel.py` |

### Mix / QA

| Sev | Finding | Location |
|-----|---------|----------|
| **M** | Bleed suppression can duck BGM audibly | `audio/bleed.py` |
| **n** | QA repair depends on translator rebuild | `stages/qa.py` |
| **n** | `settings.qa_repair` not exposed on Web UI | `config.py` |

### Lip-sync

| Sev | Finding | Location |
|-----|---------|----------|
| **M** | Web enables MuseTalk via checkbox OR select; `lip_sync=true` selects MuseTalk even if the dropdown is `none` | `app.py` |
| **n** | LatentSync / IndexTTS2 not in the default image | optional installs |
| **n** | FP16 default `lipsync_half` not on Web UI | env/CLI only |

### Tests

| Sev | Finding | Location |
|-----|---------|----------|
| **M** | No integration test for API token + browser headers | `tests/test_api.py` |
| **M** | No test asserting secrets redacted from job serialization | |
| **M** | Face-gating tests require OpenCV, which is not in `.[dev]` | `tests/test_face_gate_fast.py` |
| **n** | Broad stub-backend coverage | `test_pipeline`, `test_api` |
| **n** | GPU/conflict matrix not CI-enforced | manual RunPod |

---

## 3. Requirements scorecard (16 items)

| # | Requirement | Status | Evidence | Remaining risk |
|---|-------------|--------|----------|----------------|
| 1 | Generic **AutoDub** naming | **Partial** | UI/README “AutoDub”; package `auto-dub`; CLI `autodub` | Package vs brand mismatch |
| 2 | Web UI + CLI parity | **Gap** | Batch CLI missing `dub`/UI flags (B8); server missing some mix flags | Seasons misconfigured vs UI |
| 3 | Exact speech windows, zero overlaps, natural timing | **Partial** | Same-speaker overlap repair; distinct speakers may overlap in natural mode | “Zero overlaps” is per speaker, not global |
| 4 | No unnatural stretch; rewrite; ±8% stretch | **Met** | Rewrite-first sync; `max_stretch_pct` default 8 | Lines can still cap if rewrite budget is exhausted |
| 5 | Emotional voices; gender-safe; no Edge default; no gated HF_TOKEN | **Partial** | Gender guards; acoustic diarize without token; silent Chatterbox→Edge fallback (B18) | Unintended Edge dub on GPU |
| 6 | BGM retention and crowd layering | **Met** | 3-layer mix; `preserve_bg_vocals` / ambient bed | Demucs stub path weakens separation |
| 7 | Zero Korean bleed | **Partial** | VAD expansion + vocal-band suppression | Aggressive duck may not be fully inaudible in every mix |
| 8 | Actor prosody and emotion mimicry | **Partial** | Prosody map, envelope transfer, emotion ref; Web default bug (B6) | UI jobs could disable line emotion ref |
| 9 | Balanced voice-vs-music | **Met** | SMR/duck params; sidechain mix; `test_mix_balance.py` | QA thresholds may still miss edge mixes |
| 10 | Final QA and auto-repair | **Met** | `run_qa_repair`; `qa_repair` default true | Repair is bounded |
| 11 | Adaptive subtitles + target-language verification | **Met** | Discover/snap; language verification | Mis-tagged embedded tracks |
| 12 | Optional lip-sync **OFF** by default; `--audio-only` | **Partial** | CLI/UI defaults off; RunPod script defaulted **musetalk** (B15) | RunPod enabled lip-sync + cost |
| 13 | Optional local 4-bit LLM with verification | **Met** | Local 4-bit translator; verify gate; NLLB fallback | Dense fallback OOM |
| 14 | Single-GPU VRAM parallelization; bounded retries | **Met** | `gpu.py` worker budgets; parallel TTS/lipsync; retry helpers | Chunk GPU parallel off (B20) |
| 15 | Speed, cost, RunPod safety | **Gap** | Cost reporting and auto-stop exist; undermined by false cache markers (B15–B16), no CI tests (B13), RAM uploads (B9) | Billing surprises, failed boots |
| 16 | Rigorous non-conflict testing | **Gap** | Rich unit tests offline; no CI; truncated CLI assertion (B14); dual torch stacks untested in GHA | Regressions ship in the Docker image |

---

## 4. Suggested fix order

### Batch A — Server, config, CLI, Docker, CI, RunPod, docs

1. **Secrets & SSRF:** Never persist `llm_api_key` in `job.json`; redact API responses; never merge the server env key with a client-supplied custom `llm_base_url` and blank key.
2. **Auth:** `POST /api/auth` HttpOnly `SameSite=Strict` cookie; accept Bearer **and** cookie on API, SSE, and media downloads; prompt in `app.js` on 401.
3. **XSS:** Replace `innerHTML` with `textContent` / DOM APIs for filenames, job messages, and audit fields.
4. **Job queue:** Re-submit `queued` jobs after restart.
5. **Config parity:** Align `use_line_emotion_ref` defaults; validate overrides with `Settings.model_validate`; return HTTP 422 for invalid enums.
6. **CLI/Web/batch parity:** Add the missing `batch` flags; fix the CLI help assertion.
7. **Uploads:** Stream to disk in chunks.
8. **Docker/CI:** Install pinned deps before `COPY src`; fail the build if WhisperX/Chatterbox imports fail; implement compose `ARG`s.
9. **RunPod:** Default `AUTODUB_LIPSYNC=none`; write `.autodub_cache_ready` only after successful downloads.
10. **CI:** Add a `pytest` job that gates Docker publish and runs on pull requests.
11. **Docs:** Record this review and the requirements checklist under `docs/`; correct RunPod lip-sync defaults.

### Batch B — Pipeline / audio / sync / stages / TTS / translate / subtitles / chunks / GPU / lipsync

1. Remove silent Edge fallback when `tts==chatterbox`.
2. Chunk Demucs/ASR for long files; expose chunking on the server.
3. Safe GPU chunk workers, or document single-worker GPU.
4. Stop writing `.autodub_cache_ready` without a real download (`batch.py`).
5. Surface WhisperX vs faster-whisper in reports; tighten Demucs failure handling.
6. Health-check MuseTalk weights before advertising Stage 7.
7. Keep secret-redaction, token-auth, and dependency-smoke tests in CI.

---

## 5. Architecture map

```mermaid
flowchart TB
  subgraph ingress["Ingress"]
    UI[Web UI app.js]
    CLI[cli.py]
    API[FastAPI app.py]
  end
  subgraph queue["Job queue"]
    JS[jobs.py JobStore]
  end
  subgraph pipe["DubPipeline pipeline.py"]
    S1[extract]
    S2[transcribe]
    S3[speakers]
    S4[translate]
    S5[synthesize]
    S6[assemble + qa]
    S7[lipsync]
  end
  UI --> API
  CLI --> pipe
  API --> JS --> pipe
  S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
```

---

## 6. Closing assessment

The **core dubbing architecture** (rewrite-first sync, layered mix, bleed removal, VRAM-sized workers, checkpointing, subtitle-first, QA repair) is cohesive and reflected in tests under `tests/`. The **operational envelope** (server security, secret handling, auth, Docker/RunPod truthfulness, CI, CLI parity, RAM/upload limits) was not safe for the documented RunPod + Web UI deployment model at `2c09c80`.

**Recommended gate for production:** resolve Batch A blockers **B1–B15 and B17** before exposing port 7860; then Batch B **B16, B18–B20** before marketing GPU cloning quality guarantees.
