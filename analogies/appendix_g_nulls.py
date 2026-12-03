"""
Appendix G nulls for the Z_2^3 analogy cube.

The four checks stated for Figures 2 B and 7, on the same four
representations (spectral embeddings of fil9 P M* P, fastText
crawl-300d-2M, GloVe 840B, Qwen2.5-1.5B layer 19):

  1. A uniform random direction in R^7, the span of the seven
     characters, scored by its best |cosine|. Mean and 95th
     percentile over the draws.
  2. A uniform random orthonormal basis of that R^7. Each column
     takes its best character, repeats allowed, and the score is
     the mean of the seven |cosines|. Monte Carlo p-value against
     each observed mean.
  3. Every permutation of the eight word coordinates, with the same
     greedy assignment. Count of permutations whose mean |cosine|
     exceeds the original.
  4. The first three columns held fixed. A uniform orthonormal frame
     of the complementary four dimensions, inside the subspace
     orthogonal to the all-ones vector. p-value of the mean |cosine|
     of those four columns.

Usage (from analogies/):
  python3 appendix_g_nulls.py --text ../months/fil9.txt --window 10 \
      --model Qwen/Qwen2.5-1.5B --layer 19
"""
from __future__ import annotations

import argparse
import itertools
import os
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

import cube3_corpus_llm as c3
import new_models as nm
from cube_case import WORDS as CUBE_WORDS

_ORDER = list(CUBE_WORDS)
_TARGETS = [CUBE_WORDS[p] for p in _ORDER]
_PTS = np.array(_ORDER)
_INDEX = {"g": "0", "n": "1", "r": "2"}


def _characters(pts):
    subsets = [S for r in range(1, 4)
               for S in itertools.combinations("gnr", r)]
    i = {"g": 0, "n": 1, "r": 2}
    chi = [np.array([np.prod([p[i[c]] for c in S]) for p in pts])
           / np.sqrt(len(pts))
           for S in subsets]
    return subsets, np.stack(chi, axis=1)


def _label(subset):
    return "{" + ",".join(_INDEX[c] for c in subset) + "}"


def _load_static(source, cache_dir):
    X = nm.load_vectors(source, str(cache_dir))
    if list(nm.WORDS) != list(_TARGETS):
        X = np.stack([X[nm.WORDS.index(w)] for w in _TARGETS])
    return X


def _cases(args):
    """Eigenvector columns, in the order and signs used by the figures."""
    out = []
    Mc = c3.corpus_mstar(args, _TARGETS)
    E, _, names, ovls = c3.match_walsh(Mc, _PTS)
    out.append(("spectral", E, names, np.asarray(ovls, float)))

    cache = Path(args.ft_cache)
    for source, title in (("fasttext_crawl", "fastText"),
                          ("glove840B", "GloVe")):
        M = c3.gram_from_vectors(_load_static(source, cache))
        E, _, names, ovls = c3.match_walsh(M, _PTS)
        out.append((title, E, names, np.asarray(ovls, float)))

    llm_args = types.SimpleNamespace(
        mock=False, model=args.model, layer=args.layer,
        refresh_cache=args.refresh_cache,
    )
    X, layer, _ = c3.llm_vectors(llm_args, _TARGETS, _PTS, "appendix_g_nulls")
    E, _, names, ovls = c3.match_walsh(c3.gram_from_vectors(X), _PTS)
    out.append((f"Qwen L{layer}", E, names, np.asarray(ovls, float)))
    return out


def _greedy_means(columns, chi):
    """columns: (..., 8, k). Mean over k of the best |cosine| to a character."""
    cos = np.abs(np.einsum("...wk,wi->...ki", columns, chi))
    return cos.max(-1).mean(-1)


def _random_direction(n, rng):
    g = rng.standard_normal((n, 7))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    best = np.abs(g).max(1)
    return float(best.mean()), float(np.quantile(best, 0.95))


def _random_bases(n, rng):
    q, _ = np.linalg.qr(rng.standard_normal((n, 7, 7)))
    return np.abs(q).max(1).mean(1)


def _permutation_counts(columns, chi, observed):
    perms = np.array(list(itertools.permutations(range(8))))
    higher = tie = 0
    for start in range(0, len(perms), 4096):
        shuffled = columns[perms[start:start + 4096]]
        scores = _greedy_means(shuffled, chi)
        higher += int(np.sum(scores > observed + 1e-8))
        tie += int(np.sum(np.abs(scores - observed) <= 1e-8))
    return higher, tie, len(perms)


def _last4_p(columns, chi, observed, n, rng):
    basis = columns[:, 3:]
    q, _ = np.linalg.qr(rng.standard_normal((n, 4, 4)))
    frames = np.einsum("wc,ncq->nwq", basis, q)
    scores = _greedy_means(frames, chi)
    return float(np.mean(scores >= observed)), float(scores.mean())


def main():
    os.chdir(HERE)
    default_text = []
    for cand in (HERE.parent / "months" / "fil9.txt", HERE / "fil9"):
        if cand.exists():
            default_text = [str(cand)]
            break
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", nargs="*", default=default_text)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--wiki")
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--layer", type=int, default=19)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--ft-cache", default=".analogy_vec_cache")
    ap.add_argument("--n", type=int, default=50000,
                    help="draws for each Monte Carlo null (default 50000)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not (args.demo or args.wiki or args.text):
        raise SystemExit("provide --demo, --wiki, or --text")

    _, chi = _characters(_PTS)
    cases = _cases(args)

    print("\nobserved greedy |cos|, Figure 7 left to right")
    for title, _, names, ovls in cases:
        labels = " ".join(f"{_label(nm):>7}" for nm in names)
        nums = " ".join(f"{v:7.3f}" for v in ovls)
        print(f"  {title:>10}  {labels}")
        print(f"  {'':>10}  {nums}")
        print(f"  {'':>10}  mean {ovls.mean():.3f}    "
              f"last-4 mean {ovls[3:].mean():.3f}")

    mean, p95 = _random_direction(args.n, np.random.default_rng(args.seed))
    print(f"\nrandom direction in R^7, best |cos|  "
          f"({args.n} draws, seed {args.seed})")
    print(f"  mean {mean:.3f}    95th percentile {p95:.3f}")

    basis_scores = _random_bases(args.n, np.random.default_rng(args.seed + 1))
    print(f"\nrandom orthonormal basis of R^7, mean of 7 greedy |cos|  "
          f"({args.n} draws)")
    for title, _, _, ovls in cases:
        hits = int(np.sum(basis_scores >= ovls.mean()))
        print(f"  {title:>10}  p = {hits / args.n:.6f}  "
              f"({hits} of {args.n})")

    print("\nword permutations, all 8!")
    for title, columns, _, ovls in cases:
        higher, tie, total = _permutation_counts(columns, chi, ovls.mean())
        print(f"  {title:>10}  {higher} of {total} score higher, {tie} tie")

    print(f"\nlast 4 columns, random frame of the complement  "
          f"({args.n} draws)")
    rng = np.random.default_rng(args.seed + 2)
    for title, columns, _, ovls in cases:
        p, null_mean = _last4_p(columns, chi, ovls[3:].mean(), args.n, rng)
        print(f"  {title:>10}  p = {p:.3f}    "
              f"null mean {null_mean:.3f}    observed {ovls[3:].mean():.3f}")


if __name__ == "__main__":
    main()
