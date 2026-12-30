from pathlib import Path
p = Path("layer_dub_v35.py"); s = p.read_text()
old = '    ap.add_argument("--instances", default=None, help="K or auto: GPU model instances (multi-instance POC)")\n'
assert s.count(old) == 1
s = s.replace(old, old + '    ap.add_argument("--char-stems", dest="char_stems", action="store_true", default=False,\n'
    '                    help="v3.5.3: per-character source stems (diarize + separate overlaps) and per-character dub stems")\n')
old = '    # ==================== GLOBAL PHASE 3: Dialogue Discovery / Overlap Split / Unsubtitled BG Speech ===================='
assert s.count(old) == 1
block = '''    # ==================== v3.5.3 STEP 1: per-character source stems ====================
    v353_char = None
    if getattr(args, "char_stems", False) and cfg.baseline != "v3.2":
        try:
            import v353_char_stems as cs353
            with prof.track("v353_character_stems"):
                _hints = []
                if args.dialogues:
                    for _d in json.loads(Path(args.dialogues).read_text(encoding="utf-8")):
                        _t = (_d.get("text") or "").strip()
                        if _t.startswith("-") and _t.count("-") >= 2:
                            # Use only the interval where the split speakers actually overlap, not the whole cue.
                            _parts = split_and_tag_overlaps([dict(_d)], vocals_mono=vocals_mono, sr=orig_sr)
                            _local = []
                            for _i in range(len(_parts)):
                                for _j in range(_i + 1, len(_parts)):
                                    _a = max(float(_parts[_i]["start"]), float(_parts[_j]["start"]))
                                    _b = min(float(_parts[_i]["end"]), float(_parts[_j]["end"]))
                                    if _b > _a:
                                        _local.append((round(_a, 3), round(_b, 3)))
                            _hints.extend(_local or [(float(_d["start"]), float(_d["end"]))])
                    _spans = [(float(_d["start"]), float(_d["end"])) for _d in json.loads(Path(args.dialogues).read_text(encoding="utf-8"))]
                else:
                    _spans = []
                _ds_fp = None
                if args.show_dataset and (Path(args.show_dataset) / "character_registry.json").exists():
                    try:
                        _reg = json.loads((Path(args.show_dataset) / "character_registry.json").read_text(encoding="utf-8"))
                        _ds_fp = {k: np.asarray(v["voiceprint"], dtype=np.float32) for k, v in _reg.items() if v.get("voiceprint")}
                    except Exception:
                        _ds_fp = None
                v353_char = cs353.build_character_stems(
                    vocals_mono, orig_sr, lambda w, s_: v34.extract_speaker_embedding(spk_bundle, w, s_, device),
                    lambda w, s_: v34.predict_age_gender(ag_proc, ag_mod, w, s_, device),
                    overlap_hints=_hints, line_spans=_spans, dataset_fingerprints=_ds_fp)
                v353_char = cs353.prune_fragment_stems(
                    v353_char, orig_sr, lambda w, s_: v34.extract_speaker_embedding(spk_bundle, w, s_, device))
                cs353.save_stems(v353_char, orig_sr, out_dir / f"char_stems_{prefix}", prefix)
                print(f"[CHAR-STEMS] {len(v353_char['stems'])} character stems: {sorted(v353_char['stems'])}", flush=True)
        except Exception as _e:
            print(f"[CHAR-STEMS] disabled after error: {_e}", flush=True)
            v353_char = None

'''
s = s.replace(old, block + old)
# stacking
old = '''        dubbed_fg = np.zeros_like(no_vocals, dtype=np.float32)
        for pl in all_placements:
            for cl, st in zip(pl["clips"], pl["starts"]):
                i0 = max(0, int(round(st * orig_sr)))
                max_i1 = min(n_samples, int(round(pl["hard_max_end"] * orig_sr)))
                i1 = min(max_i1, i0 + len(cl))
                if i1 > i0:
                    seg = cl[:i1 - i0]
                    dubbed_fg[i0:i1, 0] += seg
                    dubbed_fg[i0:i1, 1] += seg
'''
assert s.count(old) == 1
new = old.replace('''                    dubbed_fg[i0:i1, 1] += seg\n''', '''                    dubbed_fg[i0:i1, 1] += seg\n                    if getattr(args, "char_stems", False) and cfg.baseline != "v3.2":\n                        # v3.5.3 STEP 3: each dubbed line goes on its own character's dub stem at its exact timestamp\n                        _ch = _char_of.get(pl["dialogue_id"], "char_unknown")\n                        if _ch not in v353_dub_stems:\n                            v353_dub_stems[_ch] = np.zeros(n_samples, dtype=np.float32)\n                        v353_dub_stems[_ch][i0:i1] += seg\n''')
new = new.replace('        dubbed_fg = np.zeros_like(no_vocals, dtype=np.float32)\n', '        dubbed_fg = np.zeros_like(no_vocals, dtype=np.float32)\n        v353_dub_stems = {}\n        _char_of = {it["dialogue_id"]: it.get("character_id", "char_unknown") for it in snapped}\n')
s = s.replace(old, new)
old = '''                dubbed_fg[i0:i1, 0] += nv_seg\n                dubbed_fg[i0:i1, 1] += nv_seg\n'''
assert s.count(old) == 1
s = s.replace(old, old + '''                if getattr(args, "char_stems", False) and cfg.baseline != "v3.2" and v353_char is not None and v353_char.get("stems"):\n                    _nvs = v353_char["stems"]\n                    _best = max(_nvs, key=lambda c: float(np.sum(np.asarray(_nvs[c][i0:i1], dtype=np.float64) ** 2)))\n                    if _best not in v353_dub_stems:\n                        v353_dub_stems[_best] = np.zeros(n_samples, dtype=np.float32)\n                    _src = np.asarray(_nvs[_best][i0:i1], dtype=np.float32)\n                    if len(_src) == i1 - i0:\n                        v353_dub_stems[_best][i0:i1] += _src\n''')
old = '''        sf.write(str(out_dir / f"layered_dub_{prefix}.wav"), final_mix, orig_sr, subtype="PCM_16")\n'''
assert s.count(old) == 1
s = s.replace(old, old + '''        if getattr(args, "char_stems", False) and cfg.baseline != "v3.2" and v353_dub_stems:\n            # v3.5.3 STEP 4: background stem + sum of per-character dub stems (DAW-style layering)\n            import v353_char_stems as cs353\n            _sd = out_dir / f"char_stems_{prefix}"\n            _sd.mkdir(parents=True, exist_ok=True)\n            for _ch, _st in v353_dub_stems.items():\n                sf.write(str(_sd / f"dub_{_ch}.wav"), _st, orig_sr, subtype="PCM_16")\n            _fg2, _mix2 = cs353.stack_final_mix(no_vocals, v353_dub_stems)\n            _err = float(np.max(np.abs(_fg2[:len(dubbed_fg)] - dubbed_fg[:len(_fg2), 0])))\n            print(f"[CHAR-STEMS] per-character dub stems={sorted(v353_dub_stems)} | stack vs legacy fg max diff={_err:.6f}", flush=True)\n''')
p.write_text(s)
print("ok")
