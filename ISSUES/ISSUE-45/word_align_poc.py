"""ISSUE-45 spec section 4b — cross-lingual word alignment POC.

The research doc calls this piece "fully solved, off-the-shelf" (FastAlign /
awesome-align / SimAlign) and suggests picking one. This POC tries **SimAlign**
first — zero-shot, pip-installable, no training data — with two execution
paths:

- ``--aligner simalign``: the real ``simalign`` package (pip install simalign),
  ``SentenceAligner`` on ``sentence-transformers/LaBSE`` (already in this
  machine's HF cache, so it runs fully offline with ``HF_HUB_OFFLINE=1``).
- ``--aligner mini``: a self-contained port of the same method (contextual
  LaBSE token embeddings → cosine-sim matrix → fwd/rev argmax, intersection,
  and the paper's itermax) using only transformers+numpy. Kept so the POC still
  runs on boxes where simalign can't be installed; also a sanity cross-check
  that the packaged and hand-rolled paths agree.

FastAlign is the stated fallback in the plan but needs a C++ build — noted in
the README, not attempted on Windows here.

The test set mixes the two verified Korean→English line pairs that survive in
``experiments/layer_pipeline/.../gpu_run_outputs`` artifacts with constructed
pairs chosen to stress what the research doc's section 3 actually worries
about: Korean SOV -> English SVO reordering moving an emotion-bearing word to
a different relative position.

Usage::

    PYTHONPATH=src python ISSUES/ISSUE-45/word_align_poc.py                 # built-in pairs
    PYTHONPATH=src python ISSUES/ISSUE-45/word_align_poc.py --aligner mini
    PYTHONPATH=src python ISSUES/ISSUE-45/word_align_poc.py --pairs my_pairs.json \
        --src-dims out/ko_word_dims.json --out out/anchors.json

``--src-dims`` points at a ``word_emotion_extract.py`` result file: when given,
each target word gets an affect *anchor* = the mean dims of the source words it
aligned to — the exact (t, value) scatter ``curve_reconstruct.py`` consumes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

LABSE_MODEL = "sentence-transformers/LaBSE"  # already in the local HF cache
SIMALIGN_LAYER = 8  # simalign's own default embedding layer


# ---------------------------------------------------------------------------
# Test pairs. `expected` lists the content-word links a correct aligner should
# produce, (src_word_index, tgt_word_index), word indices over whitespace
# tokenization. Function words (did/of/to) are left out of expectations — they
# legitimately attach to several neighbors.
# ---------------------------------------------------------------------------
PAIRS: list[dict] = [
    {
        "id": "real_bg_0004",
        "note": "real ledger pair (post2_ledger_v35.json bg_0004, verified=true)",
        "src": "깨끗하게!",
        "tgt": "Clean it up!",
        "expected": [[0, 0], [0, 2]],
    },
    {
        "id": "real_d0001",
        "note": "real ko ASR (post2_ledger_v35.json d0001) with literal gloss",
        "src": "샴페인 프리뷰 버튼",
        "tgt": "Champagne preview button",
        "expected": [[0, 0], [1, 1], [2, 2]],
    },
    {
        "id": "reorder_sov_basic",
        "note": "constructed: basic SOV->SVO — adverb and verb both move",
        "src": "나는 어제 학교에 갔어",
        "tgt": "I went to school yesterday",
        "expected": [[0, 0], [1, 4], [2, 3], [3, 1]],
    },
    {
        "id": "reorder_verb_final",
        "note": "constructed: emotion-bearing verb at ko end -> en start",
        "src": "지금 당장 여기서 나가!",
        "tgt": "Get out of here right now!",
        "expected": [[0, 5], [1, 4], [2, 3], [3, 0]],
    },
    {
        "id": "reorder_negation",
        "note": "constructed: ko sentence-final negator -> en 'don't'",
        "src": "제발 나를 떠나지 마",
        "tgt": "Please don't leave me",
        "expected": [[0, 0], [1, 3], [2, 2], [3, 1]],
    },
    {
        "id": "reorder_question",
        "note": "constructed: question word order flip",
        "src": "왜 나한테 거짓말을 했어?",
        "tgt": "Why did you lie to me?",
        "expected": [[0, 0], [1, 5], [2, 3], [3, 1]],
    },
    {
        "id": "idiomatic_miss",
        "note": "constructed: idiomatic — ko 'want to see' -> en 'miss'",
        "src": "엄마가 보고 싶어",
        "tgt": "I miss my mom",
        "expected": [[0, 3], [1, 1], [2, 1]],
    },
    {
        "id": "reorder_long",
        "note": "constructed: longer embedded-clause reorder, the hard case",
        "src": "그 여자가 나한테 왜 그랬는지 몰라",
        "tgt": "I don't know why that woman did that to me",
        "expected": [[1, 5], [2, 9], [3, 3], [5, 2]],
    },
]


# ---------------------------------------------------------------------------
# Aligner backends
# ---------------------------------------------------------------------------
def _resolve_model(name: str) -> str:
    """Prefer the cached HF snapshot dir over the hub id. transformers 4.57's
    ``_patch_mistral_regex`` issues a ``model_info`` HTTP call for hub ids even
    under ``HF_HUB_OFFLINE=1`` — a local directory path skips that path entirely
    and also avoids re-download storms when online."""
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(name, local_files_only=True)
    except Exception:
        return name


def align_simalign(src_words: list[str], tgt_words: list[str], *, layer: int = SIMALIGN_LAYER) -> dict[str, list]:
    """The real simalign package on LaBSE. Returns {method: [(i, j), ...]}."""
    from simalign import SentenceAligner

    aligner = _simalign_cache.get("aligner")
    if aligner is None:
        aligner = SentenceAligner(
            model=_resolve_model(LABSE_MODEL),
            token_type="bpe",
            matching_methods="mai",
            device="cpu",
            layer=layer,
        )
        _simalign_cache["aligner"] = aligner
    return aligner.get_word_aligns(src_words, tgt_words)


_simalign_cache: dict = {}


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_n = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b_n = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    return (a_n @ b_n.T + 1.0) / 2.0


def _iter_max(sim: np.ndarray, max_count: int = 2) -> np.ndarray:
    """Faithful numpy port of simalign's ``iter_max`` (verbatim algorithm)."""
    alpha_ratio = 0.9
    m, n = sim.shape
    forward = np.eye(n)[sim.argmax(axis=1)]
    backward = np.eye(m)[sim.argmax(axis=0)]
    inter = forward * backward.transpose()
    if min(m, n) <= 2:
        return inter
    count = 1
    while count < max_count:
        mask_x = 1.0 - np.tile(inter.sum(1)[:, np.newaxis], (1, n)).clip(0.0, 1.0)
        mask_y = 1.0 - np.tile(inter.sum(0)[np.newaxis, :], (m, 1)).clip(0.0, 1.0)
        mask = ((alpha_ratio * mask_x) + (alpha_ratio * mask_y)).clip(0.0, 1.0)
        mask_zeros = 1.0 - ((1.0 - mask_x) * (1.0 - mask_y))
        if mask_x.sum() < 1.0 or mask_y.sum() < 1.0:
            mask *= 0.0
            mask_zeros *= 0.0
        new_sim = sim * mask
        fwd = np.eye(n)[new_sim.argmax(axis=1)] * mask_zeros
        bac = np.eye(m)[new_sim.argmax(axis=0)].transpose() * mask_zeros
        new_inter = fwd * bac
        if np.array_equal(inter + new_inter, inter):
            break
        inter = inter + new_inter
        count += 1
    return inter


def _max_weight_match(sim: np.ndarray) -> np.ndarray:
    """Port of simalign's mwmf — max-cardinality max-weight bipartite match."""
    try:
        import networkx as nx
        from networkx.algorithms.bipartite.matrix import from_biadjacency_matrix
        from scipy.sparse import csr_matrix
    except Exception:
        return np.zeros_like(sim)
    m, n = sim.shape

    def permute(edge):
        if edge[0] < m:
            return edge[0], edge[1] - m
        return edge[1], edge[0] - m

    graph = from_biadjacency_matrix(csr_matrix(sim))
    matching = nx.max_weight_matching(graph, maxcardinality=True)
    res = np.zeros_like(sim)
    for edge in [permute(e) for e in matching]:
        res[edge[0], edge[1]] = 1.0
    return res


def _labse_word_vectors(src_words: list[str], tgt_words: list[str], *, layer: int):
    """Contextual per-subword vectors for both sentences + word->bpe maps.

    Mirrors ``EmbeddingLoader.get_embed_list``: one forward pass over
    ``is_split_into_words=True`` inputs, hidden state at ``layer``, special
    tokens dropped."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    cached = _mini_cache.get("model")
    if cached is None:
        model_ref = _resolve_model(LABSE_MODEL)
        tokenizer = AutoTokenizer.from_pretrained(model_ref)
        model = AutoModel.from_pretrained(model_ref, output_hidden_states=True)
        model.eval()
        cached = (tokenizer, model)
        _mini_cache["model"] = cached
    tokenizer, model = cached

    src_tokens = [tokenizer.tokenize(w) for w in src_words]
    tgt_tokens = [tokenizer.tokenize(w) for w in tgt_words]
    bpe_lists = [[tok for wl in sent for tok in wl] for sent in (src_tokens, tgt_tokens)]
    inputs = tokenizer(
        [src_words, tgt_words], is_split_into_words=True, padding=True,
        truncation=True, return_tensors="pt",
    )
    with torch.no_grad():
        hidden = model(**inputs)["hidden_states"][layer]
    vectors = [hidden[i, 1 : 1 + len(bpe_lists[i])].cpu().numpy() for i in (0, 1)]
    return vectors, src_tokens, tgt_tokens


_mini_cache: dict = {}


def _bpe_links_to_word_links(
    align_mat: np.ndarray,
    src_tokens: list[list[str]],
    tgt_tokens: list[list[str]],
) -> list[tuple[int, int]]:
    """Map a subword-level alignment matrix back to word-index links."""
    src_map = [i for i, wl in enumerate(src_tokens) for _ in wl]
    tgt_map = [j for j, wl in enumerate(tgt_tokens) for _ in wl]
    links = set()
    for i in range(min(align_mat.shape[0], len(src_map))):
        for j in range(min(align_mat.shape[1], len(tgt_map))):
            if align_mat[i, j] > 0:
                links.add((src_map[i], tgt_map[j]))
    return sorted(links)


def align_mini(src_words: list[str], tgt_words: list[str], *, layer: int = SIMALIGN_LAYER) -> dict[str, list]:
    """Self-contained SimAlign-method port — no simalign install required."""
    vectors, src_tokens, tgt_tokens = _labse_word_vectors(src_words, tgt_words, layer=layer)
    sim = _cosine_sim(vectors[0], vectors[1])
    m, n = sim.shape
    forward = np.eye(n)[sim.argmax(axis=1)]
    backward = np.eye(m)[sim.argmax(axis=0)]
    mats = {
        "fwd": forward,
        "rev": backward.transpose(),
        "inter": forward * backward.transpose(),
        "itermax": _iter_max(sim),
        "mwmf": _max_weight_match(sim),
    }
    return {name: _bpe_links_to_word_links(mat, src_tokens, tgt_tokens) for name, mat in mats.items()}


# ---------------------------------------------------------------------------
# Evaluation + anchor mapping
# ---------------------------------------------------------------------------
def score_links(links: list[tuple[int, int]], expected: list[list[int]]) -> dict:
    exp = {tuple(e) for e in expected}
    got = {tuple(l) for l in links}
    hits = exp & got
    return {
        "expected": len(exp),
        "hits": len(hits),
        "missed": sorted(list(exp - hits)),
        "recall": round(len(hits) / max(1, len(exp)), 3),
        "extra_links": len(got - exp),
        "links": sorted(got),
    }


def anchors_for_target(
    links: list[tuple[int, int]],
    src_word_dims: list[dict],
    tgt_words: list[str],
    tgt_times: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Turn cross-lingual links + per-word source dims into target-side anchors:
    the (t, arousal, valence, dominance) scatter for ``curve_reconstruct.py``."""
    anchors = []
    for j, word in enumerate(tgt_words):
        src_idx = [i for i, tj in links if tj == j]
        dims = [src_word_dims[i] for i in src_idx if i < len(src_word_dims)]
        anchor: dict = {"tgt_index": j, "tgt_word": word, "src_indices": src_idx}
        if tgt_times and j < len(tgt_times):
            a, b = tgt_times[j]
            anchor["t_start"], anchor["t_end"], anchor["t_mid"] = a, b, (a + b) / 2.0
        for key in ("arousal", "valence", "dominance"):
            vals = [float(d[key]) for d in dims if d.get(key) is not None]
            anchor[key] = round(float(np.mean(vals)), 3) if vals else None
        anchors.append(anchor)
    return anchors


def run_pairs(pairs: list[dict], *, aligner: str, verbose: bool = True) -> dict:
    results = []
    method_recall: dict[str, list[float]] = {}
    for pair in pairs:
        src_words = pair["src"].split()
        tgt_words = pair["tgt"].split()
        align = align_simalign(src_words, tgt_words) if aligner == "simalign" else align_mini(src_words, tgt_words)
        row = {"id": pair["id"], "note": pair.get("note", ""), "src": pair["src"], "tgt": pair["tgt"], "methods": {}}
        for method, links in align.items():
            if method in {"fwd", "rev"}:
                continue  # only report the fused matchings
            scored = score_links(links, pair.get("expected") or [])
            row["methods"][method] = scored
            method_recall.setdefault(method, []).append(scored["recall"])
        results.append(row)
        if verbose:
            print(f"\n=== {pair['id']} — {pair['src']}  ->  {pair['tgt']}")
            for method, scored in row["methods"].items():
                pretty = " ".join(f"{src_words[i]}:{tgt_words[j]}" for i, j in scored["links"])
                print(f"  {method:8s} recall={scored['recall']:.2f} "
                      f"missed={scored['missed']} extra={scored['extra_links']}")
                print(f"           {pretty}")
    summary = {
        "aligner": aligner,
        "n_pairs": len(results),
        "mean_recall": {m: round(float(np.mean(v)), 3) for m, v in method_recall.items()},
        "pairs": results,
    }
    if verbose:
        print("\n=== summary:", json.dumps(summary["mean_recall"], ensure_ascii=False))
    return summary


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Korean text on cp1252 consoles
    except Exception:
        pass
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--aligner", choices=["simalign", "mini"], default="simalign")
    parser.add_argument("--pairs", type=Path, help="custom pairs JSON (same shape as PAIRS)")
    parser.add_argument("--src-dims", type=Path, help="word_emotion_extract.py output for the src side")
    parser.add_argument("--out", type=Path, help="write JSON report (and anchors when --src-dims) here")
    args = parser.parse_args(argv)

    pairs = PAIRS
    if args.pairs:
        pairs = json.loads(args.pairs.read_text(encoding="utf-8"))
    summary = run_pairs(pairs, aligner=args.aligner)

    src_dims = None
    if args.src_dims:
        src_dims = json.loads(args.src_dims.read_text(encoding="utf-8")).get("words") or []
    if src_dims and len(pairs) == 1:
        pair = pairs[0]
        align = align_simalign(pair["src"].split(), pair["tgt"].split()) if args.aligner == "simalign" else align_mini(
            pair["src"].split(), pair["tgt"].split()
        )
        links = align.get("itermax") or align.get("inter") or []
        summary["target_anchors"] = anchors_for_target(links, src_dims, pair["tgt"].split())
        print("\n=== target anchors:", json.dumps(summary["target_anchors"], ensure_ascii=False, indent=2))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
