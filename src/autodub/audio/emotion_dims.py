"""Acoustic dimensional-emotion model wrapper (arousal / dominance / valence).

Ported from the deleted ``layer_pipeline`` tree's ``v3.x/v3.5.3/emotion_and_chunking.py``
(``load_emo_dim_model`` / ``predict_emo_dim``), per the unification plan's section 1.6. Wraps
``audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim``, a real fine-tuned Wav2Vec2 model that
predicts arousal/dominance/valence plus a 1024-d emotion embedding, directly from raw audio.

This is a genuinely new capability for ``src/autodub``: the existing
:func:`autodub.emotion.score_vocal_arousal` is a hand-tuned acoustic *heuristic* (RMS/pitch-motion
blend) with no learned dims model behind it at all. This module does not replace that heuristic --
it is the real model :mod:`autodub.emotion_fusion`'s ``dims`` vote is meant to be fed from, once a
caller wires it in (Phase D scope; nothing in this phase calls this module from the pipeline).

Never raises on a missing/failed load: :func:`load_emo_dim_model` returns ``(None, None)`` on any
import or download failure, and :func:`predict_emo_dim` returns a neutral 0.5/0.5/0.5 result
whenever the model (or the input audio) isn't usable -- callers must treat that neutral fallback
as "model unavailable," not as a real, confident neutral prediction.
"""

from __future__ import annotations

import time

import numpy as np

AUDEERING_DIMS_MODEL_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"


def _build_head(hidden_size: int, num_labels: int):
    import torch.nn as nn

    class _EmoDimHead(nn.Module):
        def __init__(self, hidden_size: int, num_labels: int) -> None:
            super().__init__()
            self.dense = nn.Linear(hidden_size, hidden_size)
            self.dropout = nn.Dropout(0.0)
            self.out_proj = nn.Linear(hidden_size, num_labels)

        def forward(self, features):
            import torch

            x = torch.tanh(self.dense(features))
            return self.out_proj(x)

    return _EmoDimHead(hidden_size, num_labels)


def load_emo_dim_model(device: str):
    """Load the audeering wav2vec2 dims model for Arousal/Dominance/Valence + a 1024-d emotion
    embedding. Returns ``(processor, model)``, or ``(None, None)`` if unavailable -- never
    raises, so a caller can always fall back to the acoustic heuristic
    (:func:`autodub.emotion.score_vocal_arousal`) on failure."""
    try:
        import torch
        import torch.nn as nn
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2Config, Wav2Vec2Model, Wav2Vec2Processor

        model_id = AUDEERING_DIMS_MODEL_ID
        start = time.time()
        processor = Wav2Vec2Processor.from_pretrained(model_id)
        config = Wav2Vec2Config.from_pretrained(model_id)
        backbone = Wav2Vec2Model(config)
        head = _build_head(config.hidden_size, 3)
        try:
            import safetensors.torch as st

            weights_file = hf_hub_download(model_id, "model.safetensors")
            state_dict = st.load_file(weights_file)
        except Exception:
            weights_file = hf_hub_download(model_id, "pytorch_model.bin")
            state_dict = torch.load(weights_file, map_location="cpu")
        backbone_sd = {k.replace("wav2vec2.", "", 1): v for k, v in state_dict.items() if k.startswith("wav2vec2.")}
        head_sd = {k.replace("classifier.", "", 1): v for k, v in state_dict.items() if k.startswith("classifier.")}
        backbone.load_state_dict(backbone_sd, strict=False)
        head.load_state_dict(head_sd, strict=True)

        class _EmoDimWrapper(nn.Module):
            def __init__(self, bb, hd) -> None:
                super().__init__()
                self.bb = bb
                self.hd = hd

            def forward(self, x):
                import torch

                h = self.bb(x).last_hidden_state.mean(dim=1)
                emo_latent = torch.tanh(self.hd.dense(h))
                logits = self.hd.out_proj(emo_latent)
                return emo_latent, logits

        wrapped = _EmoDimWrapper(backbone, head).to(device).eval()
        wrapped.load_seconds = time.time() - start  # metadata only; caller logs it if it wants to
        wrapped.model_id = model_id
        return processor, wrapped
    except Exception:
        return None, None


def predict_emo_dim(emo_proc, emo_mod, wav: np.ndarray, sr: int, device: str, resample_fn) -> dict:
    """Predict arousal/dominance/valence (0..1) plus a normalized 1024-d emotion embedding for
    one audio clip. ``resample_fn(wav, orig_sr, target_sr) -> np.ndarray`` lets the caller supply
    this repo's own resampler rather than this module importing one directly.

    Returns the neutral 0.5/0.5/0.5 fallback (with ``emo_emb=None``) when the model is
    unavailable or the clip is too short (<150ms) to be meaningful."""
    if emo_proc is None or emo_mod is None or wav.size < int(0.15 * sr):
        return {"arousal": 0.50, "dominance": 0.50, "valence": 0.50, "emo_emb": None}
    import torch

    y = resample_fn(wav, sr, 16000) if sr != 16000 else wav.astype(np.float32)
    y = y[: 16000 * 10]
    inputs = emo_proc(y, sampling_rate=16000, return_tensors="pt")
    x = inputs["input_values"].to(device)
    with torch.no_grad():
        hidden, logits = emo_mod(x)
        values = logits[0].detach().cpu().numpy().astype(np.float32)
        embedding = hidden[0].detach().cpu().numpy().astype(np.float32)
    embedding = embedding / (float(np.linalg.norm(embedding)) + 1e-9)
    return {
        "arousal": round(float(np.clip(values[0], 0.0, 1.0)), 3),
        "dominance": round(float(np.clip(values[1], 0.0, 1.0)), 3),
        "valence": round(float(np.clip(values[2], 0.0, 1.0)), 3),
        "emo_emb": embedding,
    }


__all__ = [
    "AUDEERING_DIMS_MODEL_ID",
    "load_emo_dim_model",
    "predict_emo_dim",
]
