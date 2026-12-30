# AutoDub v3.5.3-dev: before and after (CPU only)

No v3.5.3 cloned speech has been rendered. References come from the latest voice_refs_v353.json; the earlier dry run still contains synthetic anchors, which are not used here.

Stems are assigned from the character-stem prototype (dominant stem, or time overlap when the line is absent there). F0 is the dominant stem measurement, falling back to dry-run or baseline analysis; semitones = 12 × log2(reference F0 / source F0). The earlier dry run assigns some lines differently: party_0001 to char_02_F, party_0002 to char_03_F, and dash_0001_s2, dash_0002_s1 and dash_0002_s2 to char_02_F, char_03_F and char_04_F. Level deltas are dub minus source. Shared windows can make the recorded level measurements unreliable.

| line | stem/character | BG kept or dropped, with the reason | gender v3.5.2 → v3.5.3 | source F0 vs reference F0 (semitones) | v3.5.2 level delta vs the v3.5.3 target | emotion (SenseVoice, fused) | name map | meaning gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| party/bg_0001 | char_01 (show_char_002_F) | kept: non_overlapping_background | not dubbed → F | 322.9 → 345.1 Hz; +1.15 st | not dubbed in v3.5.2 → 0 dB (stem -30.54 LUFS) | SenseVoice happy [raw unknown]; fused happy | — | not tested in v3.5.3 |
| party/bg_0002 | char_01 (show_char_002_F) | dropped: overlaps_and_duplicates_foreground_text(party_0001) | F → F (line dropped) | 378.5 → 345.1 Hz; -1.60 st | +4.54 dB → dropped | SenseVoice happy; fused happy | — | not tested in v3.5.3 |
| party_0001 | char_01 (show_char_002_F) | n/a (foreground) | F → F | 378.5 → 345.1 Hz; -1.60 st | +5.36 dB → 0 dB (target -28.09 LUFS; gain -5.36 dB) | SenseVoice happy [raw unknown]; fused happy | — | PASS: "Champagne for everyone!" |
| party/bg_0003 | char_01 (show_char_002_F) | kept: non_overlapping_background | not dubbed → F | 280.3 → 345.1 Hz; +3.60 st | not dubbed in v3.5.2 → 0 dB (stem -28.82 LUFS) | SenseVoice happy [raw unknown]; fused happy | — | not tested in v3.5.3 |
| party/bg_0004 | char_01 (show_char_002_F) | dropped: nonverbal_vocalisation(scream_or_vocalisation_text; words=0; detector=yes): '으아아아아아'; original sound preserved | not dubbed → F (line dropped) | 279.5 → 345.1 Hz; +3.65 st | n/a (dropped) | SenseVoice happy; fused happy | — | not tested in v3.5.3 |
| party_0002 | char_01 (show_char_002_F) | n/a (foreground) | F → F | 376.3 → 345.1 Hz; -1.50 st | +5.18 dB → 0 dB (target -30.24 LUFS; gain -5.18 dB) | SenseVoice neutral [raw unknown]; fused neutral | — | PASS: "What happened?" |
| party/bg_0005 | char_02 (show_char_001_F) | dropped: source_too_short(3 hangul chars: '깨빡쳐!') | F → F (line dropped) | 272.3 → 309.2 Hz; +2.20 st | +4.66 dB → dropped | SenseVoice neutral; fused neutral | — | not tested in v3.5.3 |
| dash_0001_s1 | char_01 (show_char_001_F) | n/a (foreground) | F → F | 337.2 → 309.2 Hz; -1.50 st | +5.66 dB → 0 dB (target -29.03 LUFS; gain -5.66 dB) | SenseVoice happy [raw unknown]; fused happy | Ume Hye-rin → Um Hye-rin (TTS: Uhm Hyeh-rin) | BLOCK: "Is she the daughter of Ume Hye-rin, the renowned actress?" (added_fact(the renowned actress)) |
| dash/bg_0001 | char_01 (show_char_001_F) | dropped: low_asr_confidence(no_speech_prob=0.50) | F → F (line dropped) | 337.2 → 309.2 Hz; -1.50 st | +5.58 dB → dropped | SenseVoice neutral; fused neutral | — | not tested in v3.5.3 |
| dash_0001_s2 | char_01 (show_char_001_F) | n/a (foreground) | M → F | 437.3 → 309.2 Hz; -6.00 st (>4 st) | +5.12 dB → 0 dB (target -29.10 LUFS; gain -5.12 dB) | SenseVoice happy [raw unknown]; fused happy | Ume Hye-rin → Um Hye-rin (TTS: Uhm Hyeh-rin) | BLOCK: "What's the relationship with Ume Hye-rin?" (fact_changed(source=cause_of_death, candidate=relationship)); PASS: "What is the cause of Um Hye-rin's death?" |
| dash_0002_s1 | char_01 (show_char_001_F) | n/a (foreground) | F → F | 309.2 → 309.2 Hz; +0.00 st | +3.93 dB → 0 dB (target -27.07 LUFS; gain -3.93 dB) | SenseVoice surprised [raw unknown]; fused surprised | Ume Hye-rin → Um Hye-rin (TTS: Uhm Hyeh-rin) | not tested in v3.5.3 |
| dash_0002_s2 | char_01 (show_char_001_F) | n/a (foreground) | F → F | 325.7 → 309.2 Hz; -0.90 st | +7.40 dB → 0 dB (target -29.14 LUFS; gain -7.40 dB) | SenseVoice surprised [raw unknown]; fused surprised | — | not tested in v3.5.3 |

## Voice references

| scene | character | duration | F0 | source | dataset character | notes |
| --- | --- | --- | --- | --- | --- | --- |
| party | char_01 | 7.423 s | 345.1 Hz | own clean | show_char_002_F | — |
| party | char_02 | 7.105 s | 309.2 Hz | episode search | show_char_001_F | — |
| party | char_03 | 0.000 s | — | none | — | no voice reference of at least 3 s after all fallbacks; synthetic fallback disabled |
| dash | char_01 | 7.105 s | 309.2 Hz | episode search | show_char_001_F | reused dataset voice from party |
| dash | char_02 | 7.740 s | 222.5 Hz | episode search | show_char_004_F | — |
| dash | char_03 | 0.800 s | 307.4 Hz | own clean | show_char_003_F | short reference (<6 s); provisional until a longer clean reference is available |
