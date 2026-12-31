# Voice branch comparison (branch CPU run)

| Scene | Line | Analysis branch | Pipeline branch | Analysis voice | Actual voice | Equal |
|---|---|---|---|---|---|---|
| party | bg_0001 | 1_dataset_fingerprint | 1_dataset_fingerprint | stored:show_char_002_F | stored:show_char_002_F (345.1 Hz) | yes |
| party | bg_0002 | 1_dataset_fingerprint | 1_dataset_fingerprint | stored:show_char_002_F | dropped (not dubbed): overlaps_and_duplicates_foreground_text(party_0001) | yes |
| party | party_0001 | 1_dataset_fingerprint | 1_dataset_fingerprint | stored:show_char_002_F | stored:show_char_002_F (345.1 Hz) | yes |
| party | bg_0003 | 1_dataset_fingerprint | 1_dataset_fingerprint | stored:show_char_002_F | stored:show_char_002_F (345.1 Hz) | yes |
| party | bg_0004 | nonverbal_gate_keep_original | nonverbal_gate_keep_original | original_audio | original_audio | yes |
| party | party_0002 | 3_no_fingerprint_words_clone_and_register | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | clone:show_char_005_F (280.3 Hz) | yes |
| party | bg_0005 | 3_no_fingerprint_words_clone_and_register | 3_no_fingerprint_words_clone_and_register | clone_from_own_clean_lines | dropped (not dubbed): source_too_short(3 hangul chars: '깨빡쳐!') | yes |
| dash | dash_0001_s1 | 1_dataset_fingerprint | 1_dataset_fingerprint | stored:show_char_001_F | stored:show_char_001_F (309.2 Hz) | yes |
| dash | bg_0001 | 1_dataset_fingerprint | 1_dataset_fingerprint | stored:show_char_001_F | dropped (not dubbed): low_asr_confidence(no_speech_prob=0.50) | yes |
| dash | dash_0001_s2 | 1_dataset_fingerprint | 1_dataset_fingerprint | stored:show_char_004_F | stored:show_char_004_F (452.7 Hz) | yes |
| dash | dash_0002_s1 | 1_dataset_fingerprint | 1_dataset_fingerprint | stored:show_char_001_F | stored:show_char_001_F (309.2 Hz) | yes |
| dash | dash_0002_s2 | 1_dataset_fingerprint | 1_dataset_fingerprint | stored:show_char_001_F | stored:show_char_001_F (309.2 Hz) | yes |
