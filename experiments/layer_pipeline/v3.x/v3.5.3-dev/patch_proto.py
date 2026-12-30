from pathlib import Path
p=Path('proto_char_stems.py'); s=p.read_text()
old='''    res = cs.build_character_stems(voc, sr, embed, ga, overlap_hints=P["hints"], line_spans=spans, log=log)
'''
new='''    res = cs.build_character_stems(voc, sr, embed, ga, overlap_hints=P["hints"], line_spans=spans, log=log)
    res = cs.prune_fragment_stems(res, sr, embed, log=log)
'''
assert old in s; s=s.replace(old,new,1)
old='''    summary[scene] = {"stem_paths": paths, "n_characters": len(res["stems"]), "n_window_clusters": res["n_window_clusters"],'''
new='''    summary[scene] = {"stem_paths": paths, "n_characters": len(res["stems"]), "n_window_clusters": res["n_window_clusters"],
                      "fragment_log": res.get("fragment_log"), "merges": res.get("merges"),'''
assert old in s; s=s.replace(old,new,1)
p.write_text(s); print('ok')
