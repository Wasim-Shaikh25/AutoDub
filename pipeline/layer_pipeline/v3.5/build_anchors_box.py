#!/usr/bin/env python3
"""Pre-cache base and 6-style emotional reference anchors on the box for AutoDub v3.5.
Zero pitch-shifting! Same base voice across all styles so Character Voice Lock stays consistent.
"""
import asyncio, json, subprocess
from pathlib import Path
import edge_tts

OUT_DIR = Path("/workspace/autodub-k2/user_5min/layer_test/runpod_layer_v35/anchors_v35_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    ("male_roger_elderly",  "en-US-RogerNeural",       "M", "elderly"),
    ("male_eric",           "en-US-EricNeural",        "M", "adult"),
    ("male_christopher",    "en-US-ChristopherNeural", "M", "adult"),
    ("male_brian",          "en-US-BrianNeural",       "M", "adult"),
    ("male_andrew",         "en-US-AndrewNeural",      "M", "adult"),
    ("male_steffan",        "en-US-SteffanNeural",     "M", "adult"),
    ("male_ryan",           "en-GB-RyanNeural",        "M", "adult"),
    ("male_william",        "en-AU-WilliamNeural",     "M", "adult"),
    ("male_liam",           "en-CA-LiamNeural",        "M", "teen"),
    ("male_guy",            "en-US-GuyNeural",         "M", "teen"),
    ("male_connor",         "en-IE-ConnorNeural",      "M", "teen"),
    ("female_natasha",      "en-AU-NatashaNeural",     "F", "adult"),
    ("female_jenny",        "en-US-JennyNeural",       "F", "adult"),
    ("female_michelle",     "en-US-MichelleNeural",    "F", "adult"),
    ("female_aria",         "en-US-AriaNeural",        "F", "adult"),
    ("female_ava",          "en-US-AvaNeural",         "F", "adult"),
    ("female_emma",         "en-US-EmmaNeural",        "F", "adult"),
    ("female_clara",        "en-CA-ClaraNeural",       "F", "adult"),
    ("female_sonia",        "en-GB-SoniaNeural",       "F", "adult"),
    ("female_emily",        "en-IE-EmilyNeural",       "F", "adult"),
    ("female_molly",        "en-NZ-MollyNeural",       "F", "adult"),
    ("female_libby",        "en-GB-LibbyNeural",       "F", "adult"),
    ("female_luna",         "en-SG-LunaNeural",        "F", "adult"),
    ("female_rosa",         "en-PH-RosaNeural",        "F", "adult"),
    ("female_maisie_child", "en-GB-MaisieNeural",      "F", "child"),
    ("female_ana_child",    "en-US-AnaNeural",         "F", "child"),
]

# 6 expressive styles covering all 15 emotions (zero pitch shift!)
STYLES = {
    "neutral": {
        "text": "Today is a clear morning, and everyone is speaking calmly and naturally about what happened next.",
        "rate": "+0%", "volume": "+0%",
    },
    "angry": {
        "text": "Stop lying to me right now! I told you never to cross that line, and you completely ignored every single warning!",
        "rate": "+10%", "volume": "+18%",
    },
    "excited": {
        "text": "Wait, are you serious?! That actually worked! I cannot believe we pulled that off just in time!",
        "rate": "+9%", "volume": "+12%",
    },
    "sad": {
        "text": "I tried so hard to hold everything together... but after all this time, I just don't know if anything will ever be the same.",
        "rate": "-13%", "volume": "-10%",
    },
    "tender": {
        "text": "Hey, it's okay, take a deep breath. I'm right here with you, and we don't have to rush anything tonight.",
        "rate": "-10%", "volume": "-16%",
    },
    "tense": {
        "text": "Listen carefully, we don't have much time! Did you hear that noise outside? Please tell me the door is locked!",
        "rate": "+8%", "volume": "+5%",
    },
}

async def gen_all():
    sem = asyncio.Semaphore(12)
    async def one(key, voice, style, cfg):
        fname = f"{key}.wav" if style == "neutral" else f"{key}__{style}.wav"
        wav_p = OUT_DIR / fname
        mp3_p = OUT_DIR / fname.replace(".wav", ".mp3")
        if wav_p.exists() and wav_p.stat().st_size > 20000:
            return (key, style, str(wav_p), None)
        async with sem:
            for attempt in range(2):
                try:
                    comm = edge_tts.Communicate(cfg["text"], voice=voice, rate=cfg["rate"], volume=cfg["volume"])
                    await comm.save(str(mp3_p))
                    subprocess.run(
                        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_p), "-ar", "24000", "-ac", "1", str(wav_p)],
                        check=True, timeout=30
                    )
                    mp3_p.unlink(missing_ok=True)
                    return (key, style, str(wav_p), None)
                except Exception as e:
                    if attempt == 1:
                        return (key, style, str(wav_p), str(e))
                    await asyncio.sleep(0.4)
    tasks = [one(k, v, st, cfg) for k, v, _, _ in CANDIDATES for st, cfg in STYLES.items()]
    return await asyncio.gather(*tasks)

res = asyncio.run(gen_all())
manifest = {k: {"voice": v, "gender": g, "hint_age": a, "styles": {}} for k, v, g, a in CANDIDATES}
ok_cnt, err_cnt = 0, 0
for key, style, wav_p, err in res:
    if err:
        err_cnt += 1
        print(f"ERR {key}/{style}: {err}", flush=True)
    else:
        ok_cnt += 1
        manifest[key]["styles"][style] = Path(wav_p).name
(OUT_DIR / "anchors_box_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Pre-cached anchors done: ok={ok_cnt}, err={err_cnt}, voices={len(manifest)}")
