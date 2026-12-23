# AutoDub full architecture review: main @ 2c09c80 (Turbo PR #8 not included)

[R] = reproduced or measured on CPU. [C] = from reading code, not executed. Paths are under src/autodub/ unless shown. No GPU pod was run; repo not modified.

**pytest on main: 188 passed, 0 failed, 1 warning, 2m57s** (torch 2.16 CPU, Python 3.13, not the image's stack).

## Fix before the next build/run (Blockers)

### Security / Web
1. [R] LLM API key leaks. server/app.py create job (L152-182) stores the server's key in job config; server/jobs.py L31-34 writes it to job.json; GET /api/jobs returns it with no token set. A client-supplied llm_base_url with blank key also gets the server key attached (POST test: attacker URL + key).
2. [C] With AUTODUB_API_TOKEN set the Web UI cannot work: server/static/app.js L19-28 never sends Authorization; EventSource (L163) and media links (L211-229) cannot.

### Build
3. [R, CI build log of this commit] The published image is not the stack Dockerfile/pyproject suggest. Base torch 2.4.1+cu124 -> replaced by 2.6.0 (chatterbox-tts 0.1.7) -> replaced by 2.8.0 (`.[whisperx]`, whisperx 3.8.6). Final: torch 2.8.0, transformers 4.57.6, numpy 2.4.6, while chatterbox requires torch==2.6.0, transformers==5.2.0, numpy<2. pip prints ERROR, build passes; smoke import (Dockerfile L47) checks no versions. It did run on the last pod, but it is unsupported, unpinned (pyproject.toml L13-41) and can change on any rebuild.
4. [R] .github/workflows/docker-publish.yml: every push to main publishes :latest without tests or lint; no PR CI.

### Voices and sync (your "wrong gender" and "voice/frame mismatch" complaints)
5. [R] Current clustering on the real 10-min run's 118 lines gives only 3 speakers: male 24, female 71, "child" 23. Every woman shares one voice. The "child" lines include what read as adult reporter questions (judged from text, not by ear). audio/diarize.py classify_gender L62 (child >=255 Hz), _cluster_within_gender L394.
6. [R] Lines start early. audio/align.py L49-52 adds the 0.35s VAD pad (config.py L65) to the dub window itself and sync/engine.py L180, L198-204 places at window start. Real run: median 0.35s before the detected speech onset; 82/114 lines >=0.25s early. (Run output is from the earlier v4.2 code; this logic is unchanged.)
7. [R] stages/speakers.py VoiceBank.match L241 (cosine >=0.92 on a 16-bin spectrum) does not separate voices: 83% of male-vs-female line pairs (n=765) score above it. _shared_bank_clip L180 also matches by SPEAKER_XX label, which is arbitrary per chunk/episode. Batch and --chunks can swap voices.

### Resume, parallelism, cost
8. [C] stages/synthesize.py L176 (_cache_finished_raw_lines, L567) caches raw takes before the rewrite loop: after a crash or stage retry they count as done and are never rewritten. Nothing is cached until the whole pool returns (L161->L176), so a pod death mid-synthesis saves nothing (README says otherwise).
9. [C] synthesize.py _guard_runaway_takes (L972, returns a main-process TTS L1029-1032): after any runaway, the rewrite call (L251) passes it and tts/parallel.py L134 runs rewrites serially.
10. [C] synthesize.py L324 _resynthesize_paused_line (L890-926): on the normal parallel path loads and unloads Chatterbox for every paused line, and its take replaces the chosen one with no runaway guard.
11. [R sizes; C for OOM] Each parallel prep thread (synthesize.py L486-497, cpu_count threads) loads the whole vocals.wav (audio/prosody.py L112, audio/envelope.py L95): 213 MB per 10 min, 1.27 GB per 60 min, per thread. High RAM OOM risk on full episodes.
12. [R] Slow CPU steps: audio/mix.py _smooth_mask L414 takes 3.8s per minute of audio per call (3 call sites: L337, L395, L409), about 4 min per call on 60 min. Clustering is O(n^3): 100 lines 1.7s, 250 27.6s, 400 113s.

### Mixing, QA, output correctness
13. [R] QA auto-repair can make the mix worse. audio/qa.py repair_segment_mix L223 subtracts raw bgm*duck from an already ducked and loudness-normalised mix: test with music at +0.20 gain, 12 dB "duck" gives -0.549 (inverted, 2.7x louder). audio/qa.py measure_clarity L108 reads the unducked stem, not the mix; 20 of 118 real-run lines would be flagged. The repaired file does reach the mux (stages/assemble.py L131-151).
14. [R] Re-running Stage 6 reuses old audio: audio/mix.py _load_clip L240-245 caches by filename and never invalidates (changed clip, identical output).
15. [C] stages/extract.py L48-56: a non-OOM Demucs failure falls back to the full original mix (bgm = 12% Korean mix) and the job reports success.
16. [C] --chunks / --pick-dense-window with --subtitle: cue times are not offset to the slice (chunks.py L111-135, pipeline.py L52-66, subtitles/discover.py L42-47); sidecars are not found for chunk/.dense names (L71-80). Keyframe -c copy cuts (chunks.py L90-108) differ from planned merge offsets (L252-258, L402), causing drift.
17. [R] Default NLLB shortening breaks English: translate/base.py compress_english L25 deletes words and truncates ("Is that you?" -> "Is you?", "Get out so we can talk." -> "Get out we can talk."). It is nllb.py's rewrite_concise (L88-108) and the LLM fallback (llm.py L142).

## Layer by layer: Medium and Minor

### 1 Packaging / Docker / CI
- M: Dockerfile L31-45 copies src before pip install, so any code change rebuilds the whole dependency layer (CI builds 22-30 min; three torch versions downloaded).
- M [C]: MuseTalk cloned unpinned (L56); whisperx install failure swallowed (L42).
- M [C]: scripts/runpod_start.sh L31-32 marks cache ready even if download failed; batch.py L34-36 writes the marker without downloading.
- Minor: CMD runs /start.sh, not runpod_start.sh; comment names a missing launch_pod.py; docker-compose.yml L5-7 passes undeclared build args; download_models.sh caches large-v3, config uses large-v3-turbo; runpod_start.sh L12 and RUNPOD.md default lip-sync to musetalk.

### 2 Config / CLI / Web parity
- M [R]: config.py get_settings L160-175 and server/jobs.py L94 use model_copy, skipping validation: tts=foo, lipsync=xyz, sync_mode=zzz, translator=qq all accepted (POST tts=foo returns 200).
- M [C]: CLI batch (cli.py L188-249) lacks --audio-only, --words-per-second, --loudness-mode, --subtitle-first, --cinema-blend, --preserve-ambient-bed. --chunks path (L138-150) ignores --voice-bank and --pick-dense-window.
- M [C]: app.js L50, L153 innerHTML XSS (filename, job message); jobs.py L41-44 marks jobs re-queued but never resubmits them; app.py reads whole uploads into RAM.
- Minor: app.py L105 use_line_emotion_ref defaults False vs True elsewhere; UI lacks voice bank, chunks, batch size, half, loudness mode, words/sec; CLI lacks --min-gap-ms; dead settings config.py L59-60; lipsync_batch_size default 16 blocks auto-sizing.

### 3 Orchestration / cache / VRAM
- M [C]: checkpoint keyed on video stem only (pipeline.py L67-69, L110-115): changing --tts, --target-lang, --audio-only or lip-sync returns the old output. --no-resume does not clear stage4/stage5 caches.
- M [C]: tts/cache.py L29-50 fingerprints reference paths, not content, so audio from an old (wrong-gender) ref is reused.
- M [C]: --workers divides TTS workers (synthesize.py L87, gpu.py L385-389) although GPU chunks run one at a time (chunks.py L181).
- M [C]: parallel.py L209-216 treats any non-empty raw wav as done; vram.py L58-65 unload's del frees nothing (WhisperX may stay in VRAM).
- Minor: resumed batch runs past stop_after (pipeline.py L111-141); gpu.py L209-212 counts host cores; [R] chunk 0/6 and 1/6 both mean the first chunk.

### 4 Extract / ASR / speakers
- M [R]: Korean leak path. audio/vad.py uncovered_speech_regions L156 drops a region once 45% covered. Real run: 7.8s of 208.5s speech outside all windows (5 pieces >=0.3s, max 1.78s), where original vocals stay in the mix (mix.py L173-199).
- M [C]: each line's own slice (>=1.2s) is its clone ref, so voice identity varies line to line; may borrow another speaker's same-gender line (synthesize.py L864-876). Unclean lines (11/118) trigger a scan of all lines (L816-846).
- M [C]: several subtitle cues on one vocal window get equal slices, ignoring cue times (subtitles/align.py L53-59, L134-144).
- Minor: speakers.py L144-177 pads refs or returns 8s of silence; language.py L103-110 accepts undetected latin text as target; whisperx.DiarizationPipeline (transcribe.py L279-286) not verified against 3.8.6.

### 5 Translate / TTS / placement
- M [R]: translate/verify.py rejects real lines: "I cannot forgive you.", "Sure, I will come." (meta_chatter), "No, no, no, no!", "I did it, I did it, I did it!" (repetition). QA can then replace human subtitles with machine text.
- M [C]: expand_english (base.py) appends filler such as "with me"/"like I said"; NLLB ignores the duration budget.
- M [C]: untranslated lines are skipped without a fault record (synthesize.py L512-516); different-speaker overlaps are allowed and overruns push later lines (sync/engine.py L275-309).
- Minor: chatterbox.py L45-52 falls back to English-only silently for other languages; emotion_ref ignored whenever a speaker ref exists (L83); local_llm.py uses trust_remote_code=True. The +/-8% stretch cap itself is enforced.

### 6-7 Mix / QA / lip-sync
- M [C]: audio/bleed.py L85-111 removes most 150-4000 Hz music during speech (hurts BGM retention).
- M [C]: QA only reports drift, never fixes timing; extra duck never changes the re-measured clarity.
- M [C]: lipsync/musetalk.py _find_output L308 can fall back to the newest mp4, giving a failed window another window's video.
- M [C]: batch.py L108-110 auto-stops the pod only on success; dub/serve never stop it; no low-balance floor.
- Minor: ffmpeg.py L183-187 subtitle mux argument order is broken (unused); lipsync writes output over its own source path.

### 7b Tests / observability: where 188 passes mislead
- No test references _resynthesize_paused_line, _cache_finished_raw_lines, VoiceBank, _shared_bank_clip, repair_segment_mix directly, uncovered_speech_regions, API token auth, pick-dense-window, ChatterboxBackend, NLLB, separate_vocals or the Dockerfile.
- Pipeline tests use stub TTS/translator/backend; MuseTalk uses a fake repo. Real model signatures, CUDA/spawn behaviour, long-episode memory/time and the image's library versions are untested.
- run_qa_repair has a test, yet defect 13 passes it.

## Requirements checklist
| # | Requirement | Verdict | Evidence |
|---|---|---|---|
|1| Generic naming | PASS | no k-drama strings in repo; Korean is the default source language and named in comments/filters |
|2| Web + CLI parity | PARTIAL | cli.py L188-249, L138-150; app.js auth; items 2 and layer 2 |
|3| Exact windows, 0 overlap, natural timing | PARTIAL | item 6; engine.py L275-309 allows overlaps (0 in the real run report) |
|4| Rewrite, stretch <=8% | PARTIAL | cap OK (synthesize.py L1083-1096, engine.py L327-334); items 8, 17 |
|5| Human gender-safe voices, turbo, no Edge, no HF_TOKEN | FAIL | items 5, 7; no turbo on main; Edge fallback still in tts/factory.py L43 |
|6| BGM retention, crowd layering | PARTIAL | layers exist; bleed.py L85-111; item 13 |
|7| Zero Korean bleed | FAIL | vad.py L156 leak; extract.py L48-56 |
|8| Prosody and emotion mimicry | PARTIAL | envelope and pauses transferred; pitch only used for tone tags (audio/prosody.py L76-97, L131-140), no contour transfer |
|9| Balanced voice/music | PARTIAL | compressor, limiter, sidechain exist; item 13 |
|10| Final QA and auto-repair | FAIL | item 13; drift not repaired |
|11| Adaptive subtitles, language check | PARTIAL | item 16; language.py L103-110 |
|12| Lip-sync off by default, audio-only, gating | PARTIAL | dub/web OK; batch lacks --audio-only; RunPod scripts default musetalk |
|13| Opt-in 4-bit LLM, verify, NLLB fallback | PASS | translate/local_llm.py, factory.py, fallback.py; false rejects noted |
|14| Single-GPU full VRAM, resume, OOM step-down | PARTIAL | items 8-11; workers divide |
|15| Speed/cost/RunPod safety | FAIL | no turbo on main; items 11, 12; auto-stop only on batch success. Cost/time targets not measured here |
|16| Non-conflict testing | FAIL | item 3; no tests in CI; mock gaps above |

## Suggested fix order
1. Key leak and UI token (1, 2). 2. Pin one torch/transformers/numpy set, assert versions in the image, run pytest before publish (3, 4). 3. Remove pad from placement, fix speaker clustering/voice bank (5-7). 4. Disable QA repair (qa_repair=false) until it remixes from stems; clear _mix_tmp (13, 14). 5. Cache/rewrite/serial reload (8-10). 6. Load vocals once, FFT smoothing, faster clustering (11, 12). 7. Demucs fail-hard, chunk subtitle offsets, compress_english (15-17).
