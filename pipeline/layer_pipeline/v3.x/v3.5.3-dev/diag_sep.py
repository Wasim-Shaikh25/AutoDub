import sys, json
from pathlib import Path
import numpy as np, soundfile as sf
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE/"code"))
import layer_dub_base as v34, multi_character_fixes as fx, char_stems as cs, emotion_and_chunking as ec
DEV="cpu"
ag_proc, ag_mod = v34.load_age_gender_model(DEV)
spk = ec.load_speaker_embedder_v35(DEV)
def load(p):
    y,sr=sf.read(str(p),dtype="float32"); return (y.mean(1) if y.ndim>1 else y), sr
def info(w,sr):
    ag=v34.predict_age_gender(ag_proc,ag_mod,w,sr,DEV)
    return dict(f0=None if fx.median_f0(w,sr) is None else round(fx.median_f0(w,sr),1), g=ag.get("w2v_gender"),
      fp=round(float(ag.get("female_prob",0)),3), mp=round(float(ag.get("male_prob",0)),3), cp=round(float(ag.get("child_prob",0)),3), db=round(fx.rms_db(w),1))
out={}
for sc,regs in {"dash":[(7.62,11.612),(7.851,11.312),(8.9,11.4),(9.0,11.4),(9.131,10.551),(9.131,11.312),(11.263,13.656),(11.563,13.356),(12.3,13.4)],
                "party":[(2.627,4.88),(2.927,4.595),(28.945,30.371),(29.245,30.371)]}.items():
    voc,sr=load(ROOT/f"out/v352/demucs_{sc}/vocals.wav")
    for a,b in regs:
        mix=fx.slice_t(voc,sr,a,b)
        row={"mix":info(mix,sr)}
        for m in ["speechbrain/sepformer-libri2mix","speechbrain/sepformer-wsj02mix"]:
            st=cs.separate_region(voc,sr,a,b,m)
            row[m.split("-")[-1]]=[info(s,sr) for s in st]
            row[m.split("-")[-1]+"_cos"]=round(fx.cosine(v34.extract_speaker_embedding(spk,st[0],sr,DEV),v34.extract_speaker_embedding(spk,st[1],sr,DEV)),3)
        out[f"{sc} {a}-{b}"]=row
        print(f"{sc} {a}-{b}", json.dumps(row), flush=True)
json.dump(out,open("diag_sep.json","w"),indent=1)
