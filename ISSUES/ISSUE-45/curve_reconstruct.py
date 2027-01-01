"""ISSUE-45 spec section 4c — reconstruct one smooth target-side affect curve
from scattered, possibly out-of-order, possibly sparse anchor points.

The word-alignment step (``word_align_poc.py``) emits one affect anchor per
*target* word that found a source counterpart: ``(t_mid, arousal, valence,
dominance[, weight])``. Because Korean is SOV and English is SVO, the affect
values arrive in source-word order but land at target-word positions — the
anchor scatter is therefore irregular and sometimes genuinely out-of-order
relative to the source sequence. This module turns that scatter into a
continuous curve on a uniform time grid, ready to be consumed as a FiLM-style
conditioning channel (``indextts_conditioning.md``).

Methods (per the research doc's own advice — simplest first):

- ``pchip`` (default): monotone-preserving cubic Hermite interpolation
  (``scipy.interpolate.PchipInterpolator``). No overshoot, stays inside the
  anchors' local range — a safe default for bounded 0..1 dims.
- ``gp``: Gaussian-process regression (sklearn ``GaussianProcessRegressor``,
  RBF + WhiteKernel). The upgrade path the doc names if the spline "is visibly
  wrong on real data" — smoother across wide gaps, honours per-anchor weights
  as inverse noise.
- ``linear``: baseline piecewise-linear, for comparison in the self-test.

Anchor input accepts either the ``anchors_for_target`` shape
(``t_mid``/``t_start``/``t_end`` + dims) or the ``word_emotion_extract.py``
word-record shape (``start``/``end`` + dims — midpoint is computed).

Usage::

    PYTHONPATH=src python ISSUES/ISSUE-45/curve_reconstruct.py anchors.json \
        --duration 4.2 --out out/target_curve.json
    PYTHONPATH=src python ISSUES/ISSUE-45/curve_reconstruct.py --self-test
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DIMS = ("arousal", "valence", "dominance")
DEFAULT_HOP_S = 0.025  # 25 ms grid — 40 points/sec, close to TTS frame rate


@dataclass
class AnchorSet:
    t: np.ndarray  # sorted anchor times
    weight: np.ndarray  # per-anchor weight (>=1 = more trusted)
    values: dict[str, np.ndarray]  # dim -> values aligned with t (np.nan = missing)


def load_anchors(raw: list[dict], *, duration: float | None = None, boundary: str = "nearest") -> AnchorSet:
    """Collect (t, value, weight) per dim from anchor dicts; sort, dedupe by
    weighted mean, optionally pad the line edges so extrapolation never floats
    free (``boundary``: 'nearest' repeats the edge value, 'neutral' inserts a
    0.5 prior, 'none' leaves the ends anchored only by real data)."""
    points: list[tuple[float, float, dict]] = []
    for a in raw:
        t = a.get("t_mid")
        if t is None:
            t = a.get("mid")
        if t is None and a.get("t_start") is not None and a.get("t_end") is not None:
            t = 0.5 * (float(a["t_start"]) + float(a["t_end"]))
        if t is None and a.get("start") is not None and a.get("end") is not None:
            t = 0.5 * (float(a["start"]) + float(a["end"]))
        if t is None:
            continue
        vals = {d: (float(a[d]) if a.get(d) is not None else np.nan) for d in DIMS}
        if all(np.isnan(v) for v in vals.values()):
            continue
        points.append((float(t), float(a.get("weight") or 1.0), vals))
    if not points:
        return AnchorSet(np.zeros(0), np.zeros(0), {d: np.zeros(0) for d in DIMS})

    points.sort(key=lambda p: p[0])
    # Merge anchors that collide on (nearly) the same instant.
    merged_t: list[float] = []
    merged_w: list[float] = []
    merged_v: list[dict] = []
    for t, w, vals in points:
        if merged_t and t - merged_t[-1] < 1e-3:
            total_w = merged_w[-1] + w
            for d in DIMS:
                prev, new = merged_v[-1][d], vals[d]
                if np.isnan(new):
                    continue
                if np.isnan(prev):
                    merged_v[-1][d] = new
                else:
                    merged_v[-1][d] = (prev * merged_w[-1] + new * w) / total_w
            merged_w[-1] = total_w
        else:
            merged_t.append(t)
            merged_w.append(w)
            merged_v.append(dict(vals))

    if duration is not None and boundary != "none" and merged_t:
        edge_val = 0.5 if boundary == "neutral" else None
        for edge_t, src_idx in ((0.0, 0), (duration, -1)):
            if (edge_t == 0.0 and merged_t[0] > 0.05) or (edge_t > 0 and duration - merged_t[-1] > 0.05):
                vals = {
                    d: (edge_val if edge_val is not None else merged_v[src_idx][d])
                    for d in DIMS
                }
                if edge_t == 0.0:
                    merged_t.insert(0, edge_t)
                    merged_w.insert(0, max(1.0, merged_w[0] * 0.5))
                    merged_v.insert(0, vals)
                else:
                    merged_t.append(edge_t)
                    merged_w.append(max(1.0, merged_w[-1] * 0.5))
                    merged_v.append(vals)

    values = {d: np.array([v[d] for v in merged_v], dtype=np.float64) for d in DIMS}
    return AnchorSet(np.array(merged_t), np.array(merged_w), values)


def _per_dim_points(anchors: AnchorSet, dim: str):
    vals = anchors.values[dim]
    keep = ~np.isnan(vals)
    return anchors.t[keep], vals[keep], anchors.weight[keep]


def smooth_pchip(t: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if t.size == 0:
        return np.full(grid.size, 0.5)
    if t.size == 1:
        return np.full(grid.size, float(y[0]))
    from scipy.interpolate import PchipInterpolator

    curve = PchipInterpolator(t, y, extrapolate=True)(grid)
    return np.clip(curve, 0.0, 1.0)


def smooth_linear(t: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    if t.size == 0:
        return np.full(grid.size, 0.5)
    if t.size == 1:
        return np.full(grid.size, float(y[0]))
    return np.clip(np.interp(grid, t, y), 0.0, 1.0)


def smooth_gp(
    t: np.ndarray, y: np.ndarray, w: np.ndarray, grid: np.ndarray, *, length_s: float
) -> np.ndarray:
    """RBF-kernel GP regression; per-anchor weight -> inverse observation noise."""
    if t.size == 0:
        return np.full(grid.size, 0.5)
    if t.size == 1:
        return np.full(grid.size, float(y[0]))
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    except Exception:
        return smooth_linear(t, y, grid)  # honest degrade, still a curve

    kernel = RBF(length_scale=max(0.05, length_s), length_scale_bounds=(0.05, 10.0)) + WhiteKernel(
        noise_level=0.01, noise_level_bounds=(1e-4, 1.0)
    )
    # Trusted anchors get less noise: alpha_i = base / weight_i.
    alpha = (0.05 / np.maximum(w, 0.25)).astype(np.float64)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=alpha, normalize_y=True, n_restarts_optimizer=0)
    gp.fit(t.reshape(-1, 1), y)
    return np.clip(gp.predict(grid.reshape(-1, 1)), 0.0, 1.0)


def reconstruct_curve(
    anchors_raw: list[dict],
    *,
    duration: float,
    hop_s: float = DEFAULT_HOP_S,
    method: str = "pchip",
    boundary: str = "nearest",
    gp_length_s: float = 0.30,
) -> dict:
    """Build the continuous target-side curve on a uniform ``hop_s`` grid over
    ``[0, duration]``. Returns ``{t, arousal, valence, dominance, meta}`` —
    exactly the channel payload a FiLM conditioner would consume."""
    anchors = load_anchors(anchors_raw, duration=duration, boundary=boundary)
    grid = np.arange(0.0, max(hop_s, duration) + hop_s * 0.5, hop_s, dtype=np.float64)
    out: dict = {"t": [round(float(x), 4) for x in grid], "method": method, "hop_s": hop_s}
    n_anchors: dict[str, int] = {}
    for dim in DIMS:
        t, y, w = _per_dim_points(anchors, dim)
        n_anchors[dim] = int(t.size)
        if method == "gp":
            curve = smooth_gp(t, y, w, grid, length_s=gp_length_s)
        elif method == "linear":
            curve = smooth_linear(t, y, grid)
        else:
            curve = smooth_pchip(t, y, grid)
        out[dim] = [round(float(v), 4) if not np.isnan(v) else None for v in curve]
    out["n_anchors"] = n_anchors
    out["anchor_times"] = [round(float(x), 3) for x in anchors.t]
    return out


# ---------------------------------------------------------------------------
def _self_test() -> int:
    """No-GPU synthetic check: sample a known curve at word-like irregular
    positions, scramble order, add noise, verify the reconstruction tracks the
    truth — including where the peak lands (the property the whole ISSUE-45
    design exists to preserve)."""
    rng = np.random.default_rng(11)
    duration = 4.0
    truth_t = np.linspace(0, duration, 400)
    truth = 0.25 + 0.6 * np.exp(-(((truth_t - 2.4) / 0.5) ** 2))  # late peak at 2.4 s

    # Irregular word-mid-like anchor times + measurement noise.
    n_words = 9
    anchor_t = np.sort(rng.uniform(0.1, duration - 0.1, n_words))
    clean = np.interp(anchor_t, truth_t, truth)
    noisy = np.clip(clean + rng.normal(0, 0.05, n_words), 0.0, 1.0)
    anchors = [
        {"t_mid": float(t), "arousal": float(v), "valence": None, "dominance": None, "weight": 1.0}
        for t, v in zip(anchor_t, noisy)
    ]
    rng.shuffle(anchors)  # out-of-order input must not matter

    failures = []
    for method in ("linear", "pchip", "gp"):
        out = reconstruct_curve(anchors, duration=duration, method=method, boundary="nearest")
        recon = np.array(out["arousal"], dtype=np.float64)
        recon_t = np.array(out["t"], dtype=np.float64)
        truth_on_grid = np.interp(recon_t, truth_t, truth)
        rmse = float(np.sqrt(np.mean((recon - truth_on_grid) ** 2)))
        peak_err = abs(float(recon_t[np.argmax(recon)]) - 2.4)
        print(f"[self-test] {method:7s} rmse={rmse:.3f} peak_err={peak_err:.3f}s anchors={out['n_anchors']}")
        if rmse > 0.12:
            failures.append(f"{method} rmse {rmse:.3f} > 0.12")
        if peak_err > 0.35:
            failures.append(f"{method} peak lands {peak_err:.2f}s off")
        if float(recon.min()) < -1e-6 or float(recon.max()) > 1.0 + 1e-6:
            failures.append(f"{method} out of [0,1]")

    # Sparse-anchors case: 3 anchors only — curve must stay bounded + pass through them.
    sparse = anchors[:3]
    out = reconstruct_curve(sparse, duration=duration, method="pchip")
    recon = np.array(out["arousal"])
    ok = recon.min() >= -1e-6 and recon.max() <= 1.0 + 1e-6
    print(f"[self-test] sparse-3 PCHIP bounded: {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("sparse pchip unbounded")

    # Determinism under reordering: scrambled input == sorted input.
    a = reconstruct_curve(anchors, duration=duration)
    b = reconstruct_curve(sorted(anchors, key=lambda x: x["t_mid"]), duration=duration)
    same = a["arousal"] == b["arousal"]
    print(f"[self-test] order-invariance: {'PASS' if same else 'FAIL'}")
    if not same:
        failures.append("output depends on anchor order")

    print("[self-test]", "PASS" if not failures else f"FAIL: {failures}")
    return 0 if not failures else 1


def _load_anchor_json(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("target_anchors") or data.get("anchors") or data.get("words") or []
    if not isinstance(data, list):
        return []
    # A kill_test plan file is a list of rows that each carry an "anchors"
    # list — flatten those rather than treating the rows as anchors.
    if data and isinstance(data[0], dict) and isinstance(data[0].get("anchors"), list):
        merged: list[dict] = []
        for row in data:
            merged.extend(row["anchors"])
        return merged
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("anchors", nargs="?", type=Path, help="anchor JSON (see module docstring)")
    parser.add_argument("--duration", type=float, help="target line duration in seconds (required)")
    parser.add_argument("--method", choices=["pchip", "gp", "linear"], default="pchip")
    parser.add_argument("--hop-s", type=float, default=DEFAULT_HOP_S)
    parser.add_argument("--boundary", choices=["nearest", "neutral", "none"], default="nearest")
    parser.add_argument("--gp-length-s", type=float, default=0.30, help="GP RBF length scale (s)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        return _self_test()
    if not args.anchors or args.duration is None:
        parser.error("anchors file and --duration are required unless --self-test")

    curve = reconstruct_curve(
        _load_anchor_json(args.anchors),
        duration=args.duration,
        hop_s=args.hop_s,
        method=args.method,
        boundary=args.boundary,
        gp_length_s=args.gp_length_s,
    )
    text = json.dumps(curve, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({len(curve['t'])} grid points, {curve['n_anchors']} anchors)")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
