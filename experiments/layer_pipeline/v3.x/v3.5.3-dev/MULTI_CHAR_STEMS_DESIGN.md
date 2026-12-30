# AutoDub v3.5.3-dev: multi-character stems design

## Pipeline

Each character's speech is extracted separately, analysed separately and dubbed separately. The character tracks are combined only at the final mix, the same way background audio is mixed.

1. **Extract.** Demucs separates the scene into vocals and background (music and effects). From the vocals, detect speech and cluster single-speaker windows with `wavlm-base-plus-sv` fingerprints (0.60 s windows, 0.15 s hop, average-linkage cosine threshold 0.72). Each character gets a full-length stem, silent outside that character's speech, plus a list of segments.
2. **Analyse individually.** Transcribe and measure gender, age, F0, loudness, emotion and exact onset and offset on each character's own stem. SenseVoice supplies the emotion category and WavLM supplies emotion intensity. Disagreements between them are logged without automatically flipping the emotion.
3. **Dub per character.** Each character's lines use that character's analysis and one locked voice. Text uses a fixed spelling and pronunciation for each name, and the meaning gate blocks rewrites that add or change facts. Dubbing uses no pitch shifting and no time stretching.
4. **Stack.** Place every dubbed line at its original timestamps and sum the background and all character dub stems (`stack_final_mix`). Simultaneous speech remains simultaneous because each speaker has a separate track. Original screams, laughs and other nonverbal sounds are restored in this mix.

## Separation

Overlaps are detected from overlapping subtitles or dashes, or from a window that differs from its neighbours. SpeechBrain SepFormer trained on Libri2Mix splits each such region into two streams. WavLM-SV similarity and pitch continuity assign each stream to a character.

If both streams land on the same character but differ in pitch by at least 3 semitones, they are treated as two speakers. The stream that fits the shared character worse moves to the next best character, or to a new character if none exists. If separation is weak, the original region is restored and placed on the nearest dominant character.

A stem with less than 0.5 s of speech is a fragment. It merges into the nearest character in time if their fingerprints agree (cosine at least 0.60) or the fragment is shorter than 0.3 s. Otherwise it is dropped and the decision is logged.

## Age inheritance

Separated audio can make the age model label an adult as a child. Separated and unseparated overlap segments therefore inherit the median age and child probability of that character's clean single-speaker segments (child probability below 0.5). If the character has no clean segment, age is left unset and marked untrusted.

## Background and nonverbal filters

Background candidates are re-transcribed as 16 kHz mono audio, with padding for short clips and a second pass if the first returns nothing. The filter drops empty, too-short, garbled or low-confidence transcriptions, guesses that turn short audio into a single translated word, and duplicates of foreground dialogue. A background line overlapping foreground speech is kept only when its fingerprint proves a distinct second speaker (cosine below 0.70), from clean audio or after separation. Every decision records a reason. Retained background speakers are dubbed as additional character tracks.

Screams, laughter, gasps and other nonverbal vocalisations are identified from transcription, audio events and subwindows, including subwindows of longer background clips. They are never translated or dubbed; the original sound is preserved and excluded from voice-reference candidates.

## Voice source

The default is `dataset_or_clone`.

1. Match the character to the show's saved character dataset by WavLM-SV fingerprint (cosine at least 0.82, within-scene uniqueness) and reuse that saved voice across sections and episodes.
2. Otherwise clone a new voice from the character's own clean, single-speaker speech, aiming for 6–15 s. Exclude nonverbal sounds, overlapping or misassigned segments, and references with background bleed. Save the new voice to the show dataset.
3. If there is not enough clean speech, try these fallbacks in order, requiring at least 3 s:
   - **(a)** search the episode for the same speaker by WavLM-SV fingerprint;
   - **(b)** use the best accepted separated stream after denoising;
   - **(c)** concatenate short clean clips from that character.

A short existing reference may remain provisional until a longer one is available. If no usable reference exists, the character is blocked. Ready-made synthetic voices are used only when explicitly selected with `--voice-source synthetic`.

## Level

Each dubbed line's target level equals the level of that character's own source line. Apply a constant gain per line: `target level − dubbed level`. The previous −19.5 dB loudness floor and extra boost are removed. The comparison tolerance is 1 dB, and a pitch difference greater than 4 semitones is flagged.

## Known limits

- This version has only been checked on CPU. Cloned English speech, naturalness and emotion still need a GPU render and a listening check.
- SepFormer separates two speakers at a time. Crowded scenes and similar voices can still leak between stems or merge characters. When separation fails, the implementation places the mixture on one dominant character.
- The earlier dry run and the stem prototype assign some lines to different characters. For example, party_0002 ("What happened?") is about 280 Hz in the dry run, while its dominant stem measures 376.3 Hz. All four foreground dash lines have char_01 as their dominant stem. Line-to-character assignments need review before rendering.
- The full episode's vocals were unavailable offline, so the search used available clips. Party char_03 has no reference and is blocked. Dash char_03 has only a provisional 0.8 s reference.
- All six characters in these two scenes are recorded as female. Dash char_03 contains segments that the gender model called male, and dash char_02 is a separated-only stem with no trusted age. These need listening checks, including "Step aside!".
- Two retained party background lines remain questionable: bg_0001 ("Oh, snake! Snake! Snake! Snake!") and bg_0003, whose text was shortened during filtering.
- Many SenseVoice results were raw `emo_unknown` before the constrained pass. Some reference and line pitches still differ by more than 4 semitones.
- Level measurements in shared windows include other speakers, so individual levels must be verified on the final character dubs.
