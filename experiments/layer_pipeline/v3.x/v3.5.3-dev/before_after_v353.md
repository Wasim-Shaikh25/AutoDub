# AutoDub v3.5.3-dev: before and after (CPU only)

No v3.5.3 cloned speech has been rendered. The pipeline voice and emotion columns come from the latest CPU pipeline check, which stopped before TTS. Full-run timing must be checked on the GPU. The voice reference table below describes the earlier offline reference selection in voice_refs_v353.json.

Each line is assigned to the separated character stem whose energy dominates its window (line_assignment_v353.json). Overlapped s1/s2 lines go to different streams when the separated streams differ by 3 st or more: s1 keeps the stem of its solo part, s2 takes the other stream. Source F0 is measured on the assigned stem; semitones = 12 × log2(reference F0 / source F0). Level deltas are dub minus source.

Emotion: SenseVoice runs on the line's own character stem, 16 kHz mono, extended to at least 2 s with the same stem's surrounding audio, with ban_emo_unk=True. When the unconstrained SenseVoice answer is emo_unknown, the forced label is ignored and the category comes from the dimensional model (arousal/valence/dominance) plus text/scene context; high arousal with negative valence is angry or fearful, never happy. The dimensional model is audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim (the arousal/valence model used in this pipeline).

| line | actual pipeline voice | stem/character | BG kept or dropped, with the reason | gender v3.5.2 → v3.5.3 | source F0 vs reference F0 (semitones) | v3.5.2 level delta vs the v3.5.3 target | emotion (SenseVoice, fused) | non-verbal | voice branch | name map | meaning gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| party/bg_0001 | stored:show_char_002_F | char_01 (show_char_002_F) [dominant_stem_energy] | kept: non_overlapping_background | not dubbed → F | 327.6 → 345.1 Hz; +0.90 st | not dubbed in v3.5.2 → 0 dB (stem -30.54 LUFS) | SV raw emo_unknown; SV ban_emo_unk happy; dims aro 0.888 val 0.818; text polarity neu; final happy; pipeline ledger: SenseVoice raw unknown; forced label 'happy' ignored; high arousal 0.89 + positive valence 0.82 -> happy | verbal (dub) | fingerprint Y (show_char_002_F, cos 0.993); words Y; 1_dataset_fingerprint | — | not tested in v3.5.3 |
| party/bg_0002 | dropped (not dubbed) | char_01 (show_char_002_F) [dominant_stem_energy] | dropped: overlaps_and_duplicates_foreground_text(party_0001) | F → F (line dropped) | 378.5 Hz; no reference used (line dropped) | +4.54 dB → dropped | n/a (line dropped) | verbal (dub) | fingerprint Y (show_char_002_F, cos 0.993); words Y; 1_dataset_fingerprint | — | not tested in v3.5.3 |
| party_0001 | stored:show_char_002_F | char_01 (show_char_002_F) [dominant_stem_energy] | n/a (foreground) | F → F | 378.5 → 345.1 Hz; -1.60 st | +5.36 dB → 0 dB (target -28.09 LUFS; gain -5.36 dB) | SV raw emo_unknown; SV ban_emo_unk happy; dims aro 0.782 val 0.7; text polarity pos; final happy; pipeline ledger: SenseVoice raw unknown; forced label 'happy' ignored; high arousal 0.78 + positive valence 0.70 -> happy | verbal (dub) | fingerprint Y (show_char_002_F, cos 0.993); words Y; 1_dataset_fingerprint | — | PASS: "Champagne for everyone!" |
| party/bg_0003 | stored:show_char_002_F | char_01 (show_char_002_F) [dominant_stem_energy] | kept: non_overlapping_background | not dubbed → F | 316.4 → 345.1 Hz; +1.50 st | not dubbed in v3.5.2 → 0 dB (stem -28.82 LUFS) | SV raw emo_unknown; SV ban_emo_unk happy; dims aro 0.888 val 0.712; text polarity neu; final happy; pipeline ledger: SenseVoice raw unknown; forced label 'happy' ignored; high arousal 0.89 + positive valence 0.71 -> happy | verbal (dub) | fingerprint Y (show_char_002_F, cos 0.993); words Y; 1_dataset_fingerprint | — | not tested in v3.5.3 |
| party/bg_0004 | original_audio | char_01 (show_char_002_F) [dominant_stem_energy] | dropped: nonverbal_vocalisation(scream_or_vocalisation_text; words=0; detector=yes): '으아아아아아'; original sound preserved | not dubbed → F (line dropped) | 280.3 Hz; original audio kept | n/a (dropped) | n/a (original vocalisation kept) | nonverbal:laughter/vocalization: kept original (keep_original), no TTS words; scorecard PASS (preserved); evidence E6_prior_v353_nonverbal(nonverbal_vocalisation(scream_or_vocalisation_text; words=0; detector=yes): '으아아아아아'), E7_recheck_own_stem(re-ASR no consistent words; pieces 흐흐흐/ㅋㅋㅋㅋㅋㅋ; SenseVoice speech) | fingerprint Y (show_char_002_F, cos 0.993); words N; nonverbal_gate_keep_original | — | not tested in v3.5.3 |
| party_0002 | clone:show_char_005_F | char_02 (show_char_005_F) [fingerprint_identity_correction] | n/a (foreground) | F → F | 274.7 → 280.3 Hz; +0.35 st | +5.18 dB → 0 dB (target -30.24 LUFS; gain -5.18 dB) | SV raw emo_unknown; SV ban_emo_unk neutral; dims aro 0.727 val 0.742; text polarity neu; final surprised; pipeline ledger: SenseVoice raw unknown; forced label 'neutral' ignored; text/scene context surprised, arousal 0.73 | verbal (dub) | fingerprint N (show_char_001_F, cos 0.807); words Y; 3_no_fingerprint_words_clone_and_register | — | PASS: "What happened?" |
| party/bg_0005 | dropped (not dubbed) | char_02 (show_char_005_F) [dominant_stem_energy] | dropped: source_too_short(3 hangul chars: '깨빡쳐!') | F → F (line dropped) | 272.3 Hz; no reference used (line dropped) | +4.66 dB → dropped | n/a (line dropped) | verbal (dub) | fingerprint N (show_char_001_F, cos 0.807); words Y; 3_no_fingerprint_words_clone_and_register | — | not tested in v3.5.3 |
| dash_0001_s1 | stored:show_char_001_F | char_01 (show_char_001_F) [pair_s1_solo_part] | n/a (foreground) | F → F | 337.2 → 309.2 Hz; -1.50 st | +5.66 dB → 0 dB (target -29.03 LUFS; gain -5.66 dB) | SV raw emo_unknown; SV ban_emo_unk happy; dims aro 0.815 val 0.713; text polarity neu; final surprised; pipeline ledger: SenseVoice raw unknown; forced label 'happy' ignored; high arousal 0.81 + positive valence 0.71 -> surprised | verbal (dub) | fingerprint Y (show_char_001_F, cos 0.826); words Y; 1_dataset_fingerprint | Ume Hye-rin → Um Hye-rin (TTS: Uhm Hyeh-rin) | BLOCK: "Is she the daughter of Ume Hye-rin, the renowned actress?" (added_fact(the renowned actress)) |
| dash/bg_0001 | dropped (not dubbed) | char_01 (show_char_001_F) [dominant_stem_energy] | dropped: low_asr_confidence(no_speech_prob=0.50) | F → F (line dropped) | 337.2 Hz; no reference used (line dropped) | +5.58 dB → dropped | n/a (line dropped) | verbal (dub) | fingerprint Y (show_char_001_F, cos 0.826); words Y; 1_dataset_fingerprint | — | not tested in v3.5.3 |
| dash_0001_s2 | stored:show_char_004_F | char_02 (show_char_004_F) [pair_s2_other_separated_stream] | n/a (foreground) | M → F | 461.9 → 452.7 Hz; -0.35 st | +5.12 dB → 0 dB (target -29.10 LUFS; gain -5.12 dB) | SV raw emo_unknown; SV ban_emo_unk surprised; dims aro 0.833 val 0.449; text polarity neu; final sad; pipeline ledger: SenseVoice raw unknown; forced label 'surprised' ignored; high arousal 0.83 + negative valence 0.45 -> angry (never happy); nearby death-topic line(s) dash_0002_s1 with negative audio valence: angry->sad | verbal (dub) | fingerprint Y (show_char_004_F, cos 1.0); words Y; 1_dataset_fingerprint | Ume Hye-rin → Um Hye-rin (TTS: Uhm Hyeh-rin) | BLOCK: "What's the relationship with Ume Hye-rin?" (fact_changed(source=cause_of_death, candidate=relationship)); PASS: "What is the cause of Um Hye-rin's death?" |
| dash_0002_s1 | stored:show_char_001_F | char_01 (show_char_001_F) [dominant_stem_energy] | n/a (foreground) | F → F | 309.2 → 309.2 Hz; +0.00 st | +3.93 dB → 0 dB (target -27.07 LUFS; gain -3.93 dB) | SV raw emo_unknown; SV ban_emo_unk happy; dims aro 0.866 val 0.795; text polarity neg; final sad; pipeline ledger: SenseVoice raw unknown; forced label 'happy' ignored; high arousal 0.87 + positive valence 0.80 -> happy; dims valence 0.80 (pos) disagrees with text polarity neg: text+scene context wins category happy->sad; dims keep intensity | verbal (dub) | fingerprint Y (show_char_001_F, cos 0.826); words Y; 1_dataset_fingerprint | Ume Hye-rin → Um Hye-rin (TTS: Uhm Hyeh-rin) | not tested in v3.5.3 |
| dash_0002_s2 | stored:show_char_001_F | char_01 (show_char_001_F) [dominant_stem_energy] | n/a (foreground) | F → F | 325.7 → 309.2 Hz; -0.90 st | +7.40 dB → 0 dB (target -29.14 LUFS; gain -7.40 dB) | SV raw emo_unknown; SV ban_emo_unk happy; dims aro 0.855 val 0.746; text polarity neu; final angry; pipeline ledger: SenseVoice raw unknown; forced label 'happy' ignored; text/scene context angry (arousal 0.85, valence 0.75) | verbal (dub) | fingerprint Y (show_char_001_F, cos 0.826); words Y; 1_dataset_fingerprint | — | not tested in v3.5.3 |

## Voice references

| scene | character | duration | F0 | source | dataset character | notes |
| --- | --- | --- | --- | --- | --- | --- |
| party | char_01 | 7.423 s | 345.1 Hz | own clean | show_char_002_F | pitch check: PASS (+0.90 st); lines median source F0 327.6 Hz; lines bg_0001, bg_0002, bg_0003, bg_0004, party_0001 |
| party | char_02 | 7.105 s | 309.2 Hz | episode search | show_char_001_F | pitch check: PASS (+2.12 st); lines median source F0 273.5 Hz; lines bg_0005, party_0002 |
| party | char_03 | 0.000 s | — | none | — | no voice reference of at least 3 s after all fallbacks; synthetic fallback disabled; pitch check: not checked (no reference or no assigned lines) |
| dash | char_01 | 7.105 s | 309.2 Hz | episode search | show_char_001_F | reused dataset voice from party; pitch check: PASS (-1.20 st); lines median source F0 331.4 Hz; lines bg_0001, dash_0001_s1, dash_0002_s1, dash_0002_s2 |
| dash | char_02 | 1.620 s | 452.7 Hz | separated stream | show_char_004_F | short reference (<6 s); provisional until a longer clean reference is available; stored dataset audio replaced with own separated stream (old 222.5 Hz file backed up); pitch check: REJECTED a_episode_wavlm_sv 222.5 Hz (-12.65 st); fell back to own separated stream; lines median source F0 461.9 Hz; lines dash_0001_s2 |
| dash | char_03 | 0.800 s | 307.4 Hz | own clean | show_char_003_F | short reference (<6 s); provisional until a longer clean reference is available; pitch check: not checked (no reference or no assigned lines) |

## Notes on fingerprint tables

Match threshold: WavLM-SV cosine >= 0.82 with the same gender. Fingerprint found is decided per character. The 2m09s and clip3 character fingerprints used for the lookup are means of the v3.5.2 characters' line embeddings; the collision re-check uses separated stems.

## Latest CPU pipeline check vs analysis

| line | analysis branch | pipeline branch | pipeline stem | actual voice | reference F0 | reference duration (s) | emotion | equal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| party/bg_0001 | 1_dataset_fingerprint | 1_dataset_fingerprint | char_01 | stored:show_char_002_F | 345.1 | 7.423 | happy | yes |
| party/bg_0002 | 1_dataset_fingerprint | 1_dataset_fingerprint | char_01 | dropped (not dubbed) | — | — | — | yes |
| party/party_0001 | 1_dataset_fingerprint | 1_dataset_fingerprint | char_01 | stored:show_char_002_F | 345.1 | 7.423 | happy | yes |
| party/bg_0003 | 1_dataset_fingerprint | 1_dataset_fingerprint | char_01 | stored:show_char_002_F | 345.1 | 7.423 | happy | yes |
| party/bg_0004 | nonverbal_gate_keep_original | nonverbal_gate_keep_original | char_01 | original_audio | — | — | — | yes |
| party/party_0002 | 3_no_fingerprint_words_clone_and_register | 3_no_fingerprint_words_clone_and_register | char_02 | clone:show_char_005_F | 280.3 | 1.326 | surprised | yes |
| party/bg_0005 | 3_no_fingerprint_words_clone_and_register | 3_no_fingerprint_words_clone_and_register | char_02 | dropped (not dubbed) | — | — | — | yes |
| dash/dash_0001_s1 | 1_dataset_fingerprint | 1_dataset_fingerprint | char_01 | stored:show_char_001_F | 309.2 | 7.105 | surprised | yes |
| dash/bg_0001 | 1_dataset_fingerprint | 1_dataset_fingerprint | char_01 | dropped (not dubbed) | — | — | — | yes |
| dash/dash_0001_s2 | 1_dataset_fingerprint | 1_dataset_fingerprint | char_02 | stored:show_char_004_F | 452.7 | 1.62 | sad | yes |
| dash/dash_0002_s1 | 1_dataset_fingerprint | 1_dataset_fingerprint | char_01 | stored:show_char_001_F | 309.2 | 7.105 | sad | yes |
| dash/dash_0002_s2 | 1_dataset_fingerprint | 1_dataset_fingerprint | char_01 | stored:show_char_001_F | 309.2 | 7.105 | angry | yes |

## Fingerprint similarity: 2m09s and clip3

| character | gender | reference | ref vs own stem/lines | ref closest other (same scene) | dataset fingerprint | character vs dataset | ref vs dataset | all dataset similarities | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2m09s/char_01_M | M | v3.5.2 ready-made anchor male_steffan | — | — | — | — | — | — | no cloned reference yet |
| 2m09s/char_03_F | F | v3.5.2 ready-made anchor female_sonia | — | — | show_char_002_F | 0.883 | — | show_char_001_F 0.574, show_char_002_F 0.883, show_char_003_F 0.401, show_char_004_F 0.801 | no cloned reference yet |
| 2m09s/char_02_M | M | v3.5.2 ready-made anchor male_ryan | — | — | — | — | — | — | no cloned reference yet |
| 2m09s/char_04_F | F | v3.5.2 ready-made anchor female_molly | — | — | — | 0.709 | — | show_char_001_F 0.673, show_char_002_F 0.709, show_char_003_F 0.5, show_char_004_F 0.598 | no cloned reference yet |
| clip3/char_01_M | M | v3.5.2 ready-made anchor male_steffan | — | — | — | — | — | — | no cloned reference yet |
| clip3/char_03_M | M | v3.5.2 ready-made anchor male_eric | — | — | — | — | — | — | no cloned reference yet |
| clip3/char_05_M | M | v3.5.2 ready-made anchor male_christopher | — | — | — | — | — | — | no cloned reference yet |
| clip3/char_06_M | M | v3.5.2 ready-made anchor male_ryan | — | — | — | — | — | — | no cloned reference yet |
| clip3/char_02_F | F | v3.5.2 ready-made anchor female_sonia | — | — | — | 0.746 | — | show_char_001_F 0.746, show_char_002_F 0.705, show_char_003_F 0.561, show_char_004_F 0.648 | no cloned reference yet |
| clip3/char_07_F | F | v3.5.2 ready-made anchor female_ava | — | — | — | 0.716 | — | show_char_001_F 0.525, show_char_002_F 0.716, show_char_003_F 0.293, show_char_004_F 0.587 | no cloned reference yet |
| clip3/char_08_F | F | v3.5.2 ready-made anchor female_natasha | — | — | — | 0.682 | — | show_char_001_F 0.615, show_char_002_F 0.682, show_char_003_F 0.383, show_char_004_F 0.548 | no cloned reference yet |
| clip3/char_04_F | F | v3.5.2 ready-made anchor female_libby | — | — | — | 0.716 | — | show_char_001_F 0.606, show_char_002_F 0.708, show_char_003_F 0.371, show_char_004_F 0.716 | no cloned reference yet |
| clip3/char_09_M | M | v3.5.2 ready-made anchor male_brian | — | — | — | — | — | — | no cloned reference yet |
| clip3/char_10_F | F | v3.5.2 ready-made anchor female_aria | — | — | — | 0.708 | — | show_char_001_F 0.708, show_char_002_F 0.494, show_char_003_F 0.624, show_char_004_F 0.548 | no cloned reference yet |
| clip3/char_11_F | F | v3.5.2 ready-made anchor female_clara | — | — | show_char_001_F | 0.828 | — | show_char_001_F 0.828, show_char_002_F 0.605, show_char_003_F 0.632, show_char_004_F 0.574 | no cloned reference yet |
| clip3/char_12_M | M | v3.5.2 ready-made anchor male_andrew | — | — | — | — | — | — | no cloned reference yet |

## Voice branch per line: 2m09s

| line | character | fingerprint found | line vs stored fingerprint | has words | branch | voice | non-verbal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2m09s/sent_0001 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0002 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0003 | 2m09s/char_03_F | Y show_char_002_F (0.883) | 0.857 | Y | 1_dataset_fingerprint | stored:show_char_002_F | verbal (dub) |
| 2m09s/sent_0004 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0005 | 2m09s/char_02_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0006 | 2m09s/char_03_F | Y show_char_002_F (0.883) | 0.841 | Y | 1_dataset_fingerprint | stored:show_char_002_F | verbal (dub) |
| 2m09s/sent_0007 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0008 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0009 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0010 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0011 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0012 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0013 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0014_c1 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0014_c2 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0015 | 2m09s/char_04_F | N (best show_char_002_F, 0.709) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0016 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0017 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0018 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0019 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0020 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0021 | 2m09s/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0022 | 2m09s/char_02_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0023 | 2m09s/char_02_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| 2m09s/sent_0024 | 2m09s/char_02_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |

## Voice branch per line: clip3

| line | character | fingerprint found | line vs stored fingerprint | has words | branch | voice | non-verbal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clip3/sent_0001 | clip3/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0002 | clip3/char_03_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0003 | clip3/char_03_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0004 | clip3/char_05_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0005 | clip3/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0006 | clip3/char_06_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0007 | clip3/char_02_F | N (best show_char_001_F, 0.746) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0008 | clip3/char_02_F | N (best show_char_001_F, 0.746) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0009 | clip3/char_02_F | N (best show_char_001_F, 0.746) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0010 | clip3/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0011 | clip3/char_07_F | N (best show_char_002_F, 0.716) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0012 | clip3/char_08_F | N (best show_char_002_F, 0.682) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0013 | clip3/char_01_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0014 | clip3/char_04_F | N (best show_char_004_F, 0.716) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0015 | clip3/char_09_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0016 | clip3/char_02_F | N (best show_char_001_F, 0.746) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0017 | clip3/char_10_F | N (best show_char_001_F, 0.708) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0018 | clip3/char_11_F | Y show_char_001_F (0.828) | 0.828 | Y | 1_dataset_fingerprint | stored:show_char_001_F | verbal (dub) |
| clip3/sent_0019 | clip3/char_04_F | N (best show_char_004_F, 0.716) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| clip3/sent_0020 | clip3/char_12_M | N (best —, —) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |

## Fingerprint similarity: party and dash

| character | gender | reference | ref vs own stem/lines | ref closest other (same scene) | dataset fingerprint | character vs dataset | ref vs dataset | all dataset similarities | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| party/char_02 | F | show_char_001_F.wav | 0.898 | party/char_03 (0.603) | — | 0.807 | — | show_char_001_F 0.807, show_char_002_F 0.516, show_char_003_F 0.623, show_char_004_F 0.554 | PASS |
| party/char_01 | F | show_char_002_F.wav | 0.964 | party/char_02 (0.521) | show_char_002_F | 0.993 | 0.974 | show_char_001_F 0.467, show_char_002_F 0.993, show_char_003_F 0.421, show_char_004_F 0.786 | PASS |
| party/char_03 | F | — | — | — | — | 0.604 | — | show_char_001_F 0.604, show_char_002_F 0.453, show_char_003_F 0.454, show_char_004_F 0.602 | no reference |
| dash/char_01 | F | show_char_001_F.wav | 0.839 | dash/char_03 (0.665) | show_char_001_F | 0.826 | 0.882 | show_char_001_F 0.826, show_char_002_F 0.481, show_char_003_F 0.589, show_char_004_F 0.492 | PASS |
| dash/char_03 | F | show_char_003_F.wav | 0.813 | dash/char_01 (0.556) | show_char_003_F | 1.0 | 0.813 | show_char_001_F 0.793, show_char_002_F 0.431, show_char_003_F 1.0, show_char_004_F 0.383 | FLAG |
| dash/char_02 | F | show_char_004_F.wav | 1.0 | dash/char_01 (0.492) | show_char_004_F | 1.0 | 1.0 | show_char_001_F 0.476, show_char_002_F 0.769, show_char_003_F 0.383, show_char_004_F 1.0 | PASS |
| dash/char_02 | — | show_char_004_F.wav (rejected 222.5 Hz episode match) | 1.0 | dash/char_01 (0.492) | — | — | — | — | PASS |

## Voice branch per line: party and dash

| line | character | fingerprint found | line vs stored fingerprint | has words | branch | voice | non-verbal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| party/bg_0001 | party/char_01 | Y show_char_002_F (0.993) | 0.701 | Y | 1_dataset_fingerprint | stored:show_char_002_F | verbal (dub) |
| party/bg_0002 | party/char_01 | Y show_char_002_F (0.993) | 0.847 | Y | 1_dataset_fingerprint | stored:show_char_002_F | verbal (dub) |
| party/party_0001 | party/char_01 | Y show_char_002_F (0.993) | 0.847 | Y | 1_dataset_fingerprint | stored:show_char_002_F | verbal (dub) |
| party/bg_0003 | party/char_01 | Y show_char_002_F (0.993) | 0.959 | Y | 1_dataset_fingerprint | stored:show_char_002_F | verbal (dub) |
| party/bg_0004 | party/char_01 | Y show_char_002_F (0.993) | 0.814 | N | nonverbal_gate_keep_original | original_audio | nonverbal:laughter/vocalization: kept original; scorecard PASS (preserved) |
| party/party_0002 | party/char_02 | N (best show_char_001_F, 0.807) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| party/bg_0005 | party/char_02 | N (best show_char_001_F, 0.807) | — | Y | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | verbal (dub) |
| dash/dash_0001_s1 | dash/char_01 | Y show_char_001_F (0.826) | 0.74 | Y | 1_dataset_fingerprint | stored:show_char_001_F | verbal (dub) |
| dash/bg_0001 | dash/char_01 | Y show_char_001_F (0.826) | 0.743 | Y | 1_dataset_fingerprint | stored:show_char_001_F | verbal (dub) |
| dash/dash_0001_s2 | dash/char_02 | Y show_char_004_F (1.0) | 0.607 | Y | 1_dataset_fingerprint | stored:show_char_004_F | verbal (dub) |
| dash/dash_0002_s1 | dash/char_01 | Y show_char_001_F (0.826) | 0.697 | Y | 1_dataset_fingerprint | stored:show_char_001_F | verbal (dub) |
| dash/dash_0002_s2 | dash/char_01 | Y show_char_001_F (0.826) | 0.704 | Y | 1_dataset_fingerprint | stored:show_char_001_F | verbal (dub) |

## Within-scene fingerprint collisions

| pair | mixed cosine | separated cosine | gender | F0 | decision | note |
| --- | --- | --- | --- | --- | --- | --- |
| 2m09s char_01_M vs char_04_F | 0.822 | 0.67 | M / F | 142.6 Hz vs 158.2 Hz | keep separate | Not a real collision once measured on separated stems. char_04_F is a single 1.75 s line (sent_0015, 70.5-72.25 s), right after char_01_M; its mixed window had -14.3 dB vs -16.7 dB on the stem. Averaging many noisy short-line embeddings raises the apparent similarity. A male/female pair cannot be merged; the earlier match is a measurement issue. |
| clip3 char_01_M vs char_03_M | 0.85 | 0.849 | M / M | char_01_M 78.2, 207.6, 314.6, 197.0 Hz; char_03_M 86.5, 108.4 Hz | keep separate | pyin re-measure on separated stems (fmin 65, fmax 600) checked against YIN: char_03_M sent_0002 86.5 Hz (YIN 87.1), sent_0003 108.4 Hz; char_01_M sent_0005 207.6 Hz (YIN 206.5), sent_0013 197.0 Hz (YIN 193.4). char_01_M sent_0001 (78.2 Hz, only 14 voiced frames) and sent_0010 (314.6 Hz) show possible octave errors. Individual cross-line cosines are only 0.553-0.780, below 0.82; the averaged centroids sit above it. char_01_M itself varies widely in pitch. |
| clip3 char_04_F vs char_07_F | 0.821 | 0.69 | F / F | 329.2 Hz vs 343.1 Hz | keep separate | Separated-stem cosine falls below 0.82. sent_0014 vs sent_0011 is 0.862, but char_04_F's other line sent_0019 (subtitle credits) vs sent_0011 is 0.287. The lines are on different stems (char_02/char_01 vs char_03). |
| clip3 char_06_M vs char_12_M | 0.861 | 0.689 | M / M | no voiced pitch in either | keep separate | Both are single short lines: sent_0006 'Wow...' (0.84 s) and sent_0020 (subtitle credits, 1.38 s). The mixed-audio similarity did not hold on the separated stems (0.689). |

## clip3 stems char_01 and char_02

| pair | cosine | decision | note |
| --- | --- | --- | --- |
| clip3 stem char_01 vs clip3 stem char_02 | 0.872 | keep separate | Possible one-speaker split, but not merged: the two stems overlap in time for 21.58 s. Across segments >= 0.6 s the median cross-stem cosine is 0.504 and only 5 of 336 pairs reach 0.82 (within-stem medians 0.605 and 0.589). Stem median F0 is similar (264.5 vs 280.3 Hz). High per-line cosine is missing, so merging is not justified. |
