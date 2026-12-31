import sys, os
from pathlib import Path
from types import SimpleNamespace
HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "code"
sys.path.insert(0, str(CODE))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HOME", "/workspace/hf_cache_v353")
V = HERE.parents[2]
scene = sys.argv[1]
wav, dlg = {"party": ("bg_party_32s.wav", "dialogues_bg_party_32s.json"), "dash": ("dash_22s.wav", "dialogues_dash_22s.json")}[scene]
import layer_dub_pipeline as v35
ap_defaults = {}
args = SimpleNamespace(
    work_dir=str(HERE), wav=str(V / "bg_search" / wav), dialogues=str(V / "bg_search" / dlg),
    out_prefix=f"cpu_{scene}", source_lang="ko", target_lang="en", baseline="v3.5", tts_model=None,
    snap_mode=None, scoring_mode=None, timing_rule=None, emotion_controls=None, voice_lock=None,
    natural_pause=None, strict_name_probe=None, debias_valence=None, retry_on_late=None,
    syllable_calibration=None, hybrid_tts=False, threads=1, section_target_s=45.0, max_tts_calls=None,
    anchor_dir=str(V / "anchors_v35_cache"), show_dataset=str(HERE / f"ds_{scene}"),
    reuse_demucs_dir=str(HERE / f"demucs_{scene}"), discover_bg_speech=True, preserve_nonverbals=True,
    probe_indextts2=False, emotion_model=None, speaker_model=None, emotion_fusion=None, instances=None,
    voice_source="dataset_or_clone", nonverbal_policy="keep_original", char_stems=True, episode_vocals=None,
    episode_background=None)
import json, torch, soundfile as sf, numpy as np
import layer_dub_base as v34

# CPU-only test harness: the 7B LLM (15 GB) is killed by the OOM killer on this 15 GB machine.
from transformers import AutoModelForCausalLM, AutoTokenizer
small = "/workspace/pbr-poc-qwen/outputs/models/Qwen__Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(small)
mod = AutoModelForCausalLM.from_pretrained(small, torch_dtype=torch.float32).eval()

class StubTTS:
    """Returns the character's own prompt audio. Test audio only."""
    def generate(self, text, audio_prompt_path=None, **kw):
        y, sr = sf.read(audio_prompt_path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(1)
        y = v34.resample_audio(y, sr, 24000)
        return torch.tensor(np.asarray(y, dtype=np.float32)).unsqueeze(0)

mode = sys.argv[2] if len(sys.argv) > 2 else "branch"
class StopAfterBranch(BaseException):
    pass

snap = HERE / f"ledger_branch_{scene}.json"
Led = v35.PipelineLedger
orig_freeze = Led.freeze
current = {}

def save_snapshot(self):
    snap.write_text(json.dumps({"prefix": self.prefix, "lines": self.lines, "conflicts": self.conflicts,
                                "global_checks": self.global_checks}, indent=2, ensure_ascii=False, default=str))

def freeze(self, line_id, step_name, fields):
    current["ledger"] = self
    if mode == "branch" and step_name not in ("step_1_speech_detect",) and "voice_refs" not in step_name:
        pass
    orig_freeze(self, line_id, step_name, fields)
    if step_name == "step_3b_voice_branch":
        save_snapshot(self)
    elif (HERE / f"out/voice_refs_cpu_{scene}.json").exists() and mode == "branch":
        save_snapshot(self)
        raise StopAfterBranch()

Led.freeze = freeze
if os.environ.get("V353_FRESH_BG") != "1":
    import copy
    def _recorded_bg(*a, **kw):
        d = json.loads((HERE.parent / "dry_run_v353.json").read_text())
        rows = copy.deepcopy(d[scene]["bg_candidates_v352"])
        for row in rows:
            row.pop("retranscribe", None)
        print(f"[CPU-CHECK] replaying {len(rows)} recorded background candidates for {scene}", flush=True)
        return rows
    v35.discover_unsubtitled_bg_speech = _recorded_bg

if mode == "emotion":
    # Capture the complete pre-TTS ledger, including emotions and preserved non-verbal audio.
    def _stop_before_tts(*a, **kw):
        caller = sys._getframe(1)
        bursts = caller.f_locals.get("nonverbal_bursts", [])
        (HERE / f"nonverbal_branch_{scene}.json").write_text(
            json.dumps(bursts, indent=2, ensure_ascii=False, default=str))
        raise StopAfterBranch()
    v35.build_silence_sections = _stop_before_tts

shared = {"llm": (tok, mod), "tts::ChatterboxTTS": (StubTTS(), 24000)}
try:
    v35.run_pipeline(args, shared_models=shared)
except StopAfterBranch:
    print("[CPU-CHECK] stopped after voice branch decisions", flush=True)
finally:
    if "ledger" in current:
        save_snapshot(current["ledger"])

