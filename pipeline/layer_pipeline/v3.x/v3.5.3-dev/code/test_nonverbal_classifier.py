#!/usr/bin/env python3
"""CPU regression tests for the v3.5.3 nonverbal intake rule."""
import numpy as np
import multi_character_fixes as fx

def main():
    drop = ["으아아아아아", "아아아아아", "하하하하", "ㅋㅋㅋㅋ", "흐흑흑", "으아악", "Ahhhh!", "[screams]", "하 하 하"]
    keep = ["네", "아니", "아니 아니 아니", "사랑해!", "아이", "우유", "오이", "빨리 빨리", "Stop!", "샴페인",
            "아 가자", "너무 잘해! 매주 일요일에 만나요!", "안녕하세요"]
    for t in drop:
        assert fx.classify_nonverbal_v353(t)["nonverbal"], t
    for t in keep:
        assert not fx.classify_nonverbal_v353(t, detector=True, events=["laughter"])["nonverbal"], t
    assert fx.classify_nonverbal_v353("헉", detector=True)["nonverbal"]
    sr = 16000
    t = np.arange(sr) / sr
    x = np.concatenate([np.zeros(3200), 0.1 * np.sin(2 * np.pi * 300 * t), np.zeros(3200)]).astype(np.float32)
    c = {"dialogue_id": "bg_0004", "start": 0.2, "end": 1.2, "src_asr": "으아아아아아",
         "text": "It's really crispy.", "is_bg_speech": True}
    kept, dec = fx.filter_bg_candidates([c], [], x, sr)
    assert not kept and dec[0]["preserve_original"] and dec[0]["nonverbal_burst"]["kind"] == "nonverbal"
    k, d, b = fx.filter_nonverbal_lines_v353([c], x, sr)
    assert not k and len(b) == 1
    print("NONVERBAL TESTS PASS")

if __name__ == "__main__":
    main()
