#!/usr/bin/env python3
"""
analogy_irrep_heatmaps.py

Heatmaps and column-average cosine similarities for the Z_2^3 linear-analogy
family {king, queen, kings, queens, man, woman, men, women}, for any set of
pretrained static word embeddings.

For each model the script
  1. pulls the 8 word vectors,
  2. centers them across the 8 words and takes the 7 principal components
     (each PC is a unit vector over the 8 words, orthogonal to the others),
  3. compares every PC with the 7 non-trivial characters (irreps) of Z_2^3,
  4. assigns each PC an irrep and reports the per-column |cos| and its mean,
  5. draws (top) the sign-aligned PCs over the words and (bottom) the
     |cos| matrix between irreps and PCs,
  6. prints where the score falls against a random-vector null and against
     the 30 distinct relabelings of the cube.

USAGE
  # Default: GloVe 840B and fastText Common Crawl, streamed from the official
  # zips. Only the first part of each archive is downloaded (the 8 words are
  # frequent, so they sit near the top of the files).
  python analogy_irrep_heatmaps.py

  # Local files (.txt / .vec / .zip / word2vec .bin). NAME=PATH, repeatable.
  python analogy_irrep_heatmaps.py \
      --model "GloVe 840B=/data/glove.840B.300d.txt" \
      --model "fastText crawl=/data/crawl-300d-2M.vec" \
      --model "word2vec GNews=/data/GoogleNews-vectors-negative300.bin" \
      --model "GloVe 6B=/data/glove.6B.300d.txt"

  # Assignment rule: 'closest' (each PC takes its closest irrep, repeats
  # allowed) or 'norepeat' (PCs pick in order, an irrep can be used once).
  python analogy_irrep_heatmaps.py --assign norepeat

Requires numpy and matplotlib.
"""
import argparse
import io
import itertools
import os
import struct
import sys
import urllib.request
import zipfile
import zlib

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from cube_case import WORDS as CUBE_WORDS
from cube3_corpus_llm import (
    draw_overlay, gram_from_vectors, match_walsh, subset_label,
)

_ORDER = list(CUBE_WORDS)
_PTS = np.array(_ORDER)
_TARGETS = [CUBE_WORDS[p] for p in _ORDER]

# --------------------------------------------------------------------------
# The word family and its group structure
# --------------------------------------------------------------------------
WORDS = ["king", "queen", "kings", "queens", "man", "woman", "men", "women"]
ATTRS = {  # +1 / -1 coding of each attribute, in the order of WORDS
    "royalty":   [+1, +1, +1, +1, -1, -1, -1, -1],
    "gender":    [+1, -1, +1, -1, +1, -1, +1, -1],
    "plurality": [+1, +1, -1, -1, +1, +1, -1, -1],
}
ABBR = {"royalty": "R", "gender": "G", "plurality": "P"}


def build_characters():
    """7 non-trivial characters of Z_2^3 as unit vectors over the 8 words."""
    names = list(ATTRS)
    chars, long_labels, short_labels = [], [], []
    for r in (1, 2, 3):
        for subset in itertools.combinations(names, r):
            v = np.prod([ATTRS[a] for a in subset], axis=0).astype(float)
            chars.append(v / np.sqrt(len(v)))
            long_labels.append(" x ".join(subset))
            short_labels.append("".join(ABBR[a] for a in subset))
    return np.array(chars).T, long_labels, short_labels  # (8, 7)


CHI, IRREP_LONG, IRREP_SHORT = build_characters()

# Known archives: key -> (url, display name)
KNOWN = {
    "glove840B": ("https://nlp.stanford.edu/data/glove.840B.300d.zip",
                  "GloVe 840B 300d (Common Crawl)"),
    "fasttext_crawl": ("https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip",
                       "fastText crawl-300d-2M (Common Crawl)"),
    "fasttext_wikinews": ("https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M.vec.zip",
                          "fastText wiki-news-300d-1M"),
}
DEFAULT_MODELS = ["fasttext_crawl", "glove840B"]


# --------------------------------------------------------------------------
# Reading vectors
# --------------------------------------------------------------------------
def _scan_text_lines(lines, wanted):
    """Scan an iterable of text lines ('word v1 v2 ...'); stop once all found."""
    found, dim = {}, None
    for n, line in enumerate(lines):
        sp = line.find(" ")
        if sp <= 0:
            continue
        tok = line[:sp]
        if n == 0 and len(line.split()) == 2:  # fastText / word2vec text header
            continue
        if tok in wanted and tok not in found:
            vals = np.array(line[sp + 1:].split(), dtype=np.float64)
            if dim is None:
                dim = len(vals)
            if len(vals) == dim:
                found[tok] = vals
                if len(found) == len(wanted):
                    break
    return found


def _read_word2vec_bin(path, wanted):
    found = {}
    with open(path, "rb") as f:
        vocab, dim = map(int, f.readline().split())
        nbytes = 4 * dim
        for _ in range(vocab):
            chars = []
            while True:
                c = f.read(1)
                if c == b" " or c == b"":
                    break
                if c != b"\n":
                    chars.append(c)
            word = b"".join(chars).decode("utf-8", errors="ignore")
            buf = f.read(nbytes)
            if word in wanted:
                found[word] = np.frombuffer(buf, dtype="<f4").astype(np.float64)
                if len(found) == len(wanted):
                    break
    return found


def _stream_zip_lines(url, chunk=1 << 20):
    """Yield text lines of the first member of a remote zip, decompressing on
    the fly, so the caller can stop early without downloading the archive."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        head = resp.read(30)
        sig, _, _, method, _, _, _, _, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", head)
        if sig != 0x04034B50:
            raise RuntimeError("not a zip archive")
        if method not in (0, 8):
            raise RuntimeError(f"unsupported zip compression method {method}")
        resp.read(nlen + xlen)
        dec = zlib.decompressobj(-15) if method == 8 else None
        tail, got = b"", 0
        while True:
            raw = resp.read(chunk)
            if not raw:
                break
            got += len(raw)
            data = dec.decompress(raw) if dec else raw
            parts = (tail + data).split(b"\n")
            tail = parts.pop()
            for p in parts:
                yield p.decode("utf-8", errors="ignore")
            print(f"\r    downloaded {got / 1e6:6.0f} MB", end="", file=sys.stderr)
        if tail:
            yield tail.decode("utf-8", errors="ignore")


def load_vectors(source, cache_dir):
    """source: a KNOWN key, or a path to .txt/.vec/.zip/.bin. Returns (8, D)."""
    os.makedirs(cache_dir, exist_ok=True)
    tag = "".join(c if c.isalnum() else "_" for c in os.path.basename(source))
    cache = os.path.join(cache_dir, f"{tag}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        if list(z["words"]) == WORDS:
            return z["X"]
    wanted = set(WORDS)
    if source in KNOWN:
        url = KNOWN[source][0]
        print(f"  streaming {url}", file=sys.stderr)
        try:
            gen = _stream_zip_lines(url)
            found = _scan_text_lines(gen, wanted)
            gen.close()
        except Exception as e:  # network or archive problem: fall back to a manual download
            raise RuntimeError(f"streaming failed ({e}). Download {url} yourself and pass "
                               f'--model "NAME=/path/to/file.zip"') from e
        print("", file=sys.stderr)
    elif source.endswith(".bin"):
        found = _read_word2vec_bin(source, wanted)
    elif source.endswith(".zip"):
        with zipfile.ZipFile(source) as zf:
            member = max(zf.infolist(), key=lambda m: m.file_size)
            with zf.open(member) as fh:
                found = _scan_text_lines(io.TextIOWrapper(fh, encoding="utf-8", errors="ignore"), wanted)
    else:
        with open(source, encoding="utf-8", errors="ignore") as fh:
            found = _scan_text_lines(fh, wanted)
    missing = [w for w in WORDS if w not in found]
    if missing:
        raise RuntimeError(f"{source}: words not found: {missing}")
    X = np.stack([found[w] for w in WORDS])
    np.savez(cache, X=X, words=np.array(WORDS))
    return X


# --------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------
def pca_over_words(X):
    """Center across the 8 words; return PCs over words (8, 7) and variance share."""
    Xc = X - X.mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    k = len(WORDS) - 1
    return U[:, :k], (S[:k] ** 2) / np.sum(S[:k] ** 2), Xc


def batch_assign(C, rule):
    """C: (B, n_irrep, n_pc) of |cos|. Returns (idx, val), each (B, n_pc)."""
    B, n_irrep, n_pc = C.shape
    if rule == "closest":
        return C.argmax(1), C.max(1)
    idx = np.empty((B, n_pc), dtype=int)
    val = np.empty((B, n_pc))
    used = np.zeros((B, n_irrep), dtype=bool)
    rows = np.arange(B)
    for j in range(n_pc):
        col = np.where(used, -1.0, C[:, :, j])
        i = col.argmax(1)
        idx[:, j], val[:, j] = i, col[rows, i]
        used[rows, i] = True
    return idx, val


def structured_invariant_fraction(K):
    """Share of the Gram matrix's non-isotropic energy that is diagonal in the
    character basis (1 = exactly Z_2^3-invariant). K: (..., 8, 8), centered.
    The isotropic part is removed first because it is invariant under every
    relabeling and would otherwise push the fraction toward 1."""
    Kt = np.einsum("wk,...wv,vl->...kl", CHI, K, CHI)
    d = np.diagonal(Kt, axis1=-2, axis2=-1)
    off = (Kt ** 2).sum((-2, -1)) - (d ** 2).sum(-1)
    dd = ((d - d.mean(-1, keepdims=True)) ** 2).sum(-1)
    return dd / (dd + off)


def random_null(rule, dim, n=20000, seed=0):
    """Random Gaussian vectors for the 8 words: null for the column score and
    for the structured invariant fraction."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, 7, 7)))  # PCs of random vectors
    score = batch_assign(np.abs(Q), rule)[1].mean(1)
    m = min(n, 4000)
    Z = rng.standard_normal((m, 8, dim))
    Z -= Z.mean(1, keepdims=True)
    frac = structured_invariant_fraction(Z @ Z.transpose(0, 2, 1))
    return score, frac


def relabeling_null(U, K, rule):
    """All 8! relabelings of the words; the scores take at most 30 distinct
    values (one per coset of the affine group of Z_2^3)."""
    perms = np.array(list(itertools.permutations(range(8))))
    C = np.abs(np.einsum("wk,pwj->pkj", CHI, U[perms]))
    score = batch_assign(C, rule)[1].mean(1)
    Kp = K[perms[:, :, None], perms[:, None, :]]
    frac = structured_invariant_fraction(Kp)
    return score, frac


def n_distinct_above(values, observed, tol=1e-7):
    distinct = np.unique(np.round(values, 7))
    return int((distinct > observed + tol).sum()), len(distinct)


def _short_title(name):
    n = name.lower()
    if "fasttext" in n or "fast text" in n:
        return "Word2Vec"
    if "glove" in n:
        return "GloVe"
    return name


def analyse(name, X, rule):
    U, var, Xc = pca_over_words(X)
    C = np.abs(CHI.T @ U)  # (7 irreps, 7 PCs)
    E, Th, names, ovls = match_walsh(gram_from_vectors(X), _PTS)
    out = {"name": name, "U": U, "var": var, "C": C, "dim": X.shape[1],
           "E": E, "Th": Th, "names": names, "ovls_m": ovls}
    for r in ("closest", "norepeat"):
        idx, val = batch_assign(C[None], r)
        out[r] = (idx[0], val[0])
    idx, val = out[rule]
    out["signs"] = np.sign((CHI[:, idx] * U).sum(0))
    out["score"] = val.mean()
    K = Xc @ Xc.T
    out["frac"] = float(structured_invariant_fraction(K))
    null_s, null_f = random_null(rule, X.shape[1])
    out["p_random"] = float((null_s >= out["score"]).mean())
    out["null_mean"] = float(null_s.mean())
    out["p_random_frac"] = float((null_f >= out["frac"]).mean())
    out["null_frac_mean"] = float(null_f.mean())
    perm_s, perm_f = relabeling_null(U, K, rule)
    out["perm_score"] = n_distinct_above(perm_s, out["score"])
    out["perm_frac"] = n_distinct_above(perm_f, out["frac"])
    return out


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def draw(results, rule, path):
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "font.size": 20, "axes.titlesize": 24, "axes.labelsize": 22,
        "xtick.labelsize": 20, "ytick.labelsize": 20, "legend.fontsize": 20,
    })
    tick_fs, title_fs = 20, 24
    cmap = plt.cm.RdBu_r
    stack = np.stack([np.stack([r["E"], r["Th"]]) for r in results])
    vm = max(float(np.max(np.abs(stack))), 1e-12)
    norm = Normalize(vmin=-vm, vmax=vm)
    m = len(results)
    fig, ax = plt.subplots(1, m, figsize=(6.2 * m, 6.4), squeeze=False)
    ax = ax[0]
    for i, r in enumerate(results):
        names = [subset_label(nm) for nm in r["names"]]
        draw_overlay(ax[i], r["E"], r["Th"], names, r["ovls_m"], _TARGETS,
                     norm, cmap, _short_title(r["name"]),
                     ytick=(i == 0), xlabel=False, show_overlap=False,
                     tick_fs=tick_fs, title_fs=title_fs, xtick_fs=20, xrot=45)
    fig.subplots_adjust(left=0.12, right=0.84, top=0.90, bottom=0.28,
                        wspace=0.08)
    fig.canvas.draw()
    p0, p1 = ax[0].get_position(), ax[-1].get_position()
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([p1.x1 + 0.02, p1.y0, 0.02, p1.height])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.ax.tick_params(labelsize=20)
    h_emp = Line2D([0], [0], marker="s", color="none",
                   markerfacecolor="0.35", markeredgecolor="none", ms=16)
    h_th = Line2D([0], [0], marker="s", color="none",
                  markerfacecolor="none", markeredgecolor="0.35",
                  markeredgewidth=2.6, ms=18)
    fig.legend([h_emp, h_th], ["empirical", "theory"],
               loc="upper center", ncol=2, fontsize=22, frameon=False,
               bbox_to_anchor=(0.5 * (p0.x0 + p1.x1), p0.y0 - 0.14),
               bbox_transform=fig.transFigure)
    fig.savefig(f"{path}.pdf", bbox_inches="tight")
    fig.savefig(f"{path}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def report(results, rule, path):
    lines = ["model,pc,variance_share,irrep_closest,cos_closest,irrep_norepeat,cos_norepeat"]
    for r in results:
        print(f"\n=== {r['name']}  ({r['dim']}d) ===")
        ci, cv = r["closest"]
        ni, nv = r["norepeat"]
        print("  PC   var%   closest irrep        cos   | no-repeat irrep      cos")
        for j in range(len(cv)):
            print(f"  {j + 1}   {100 * r['var'][j]:5.1f}   {IRREP_LONG[ci[j]]:<20s} {cv[j]:.3f} | "
                  f"{IRREP_LONG[ni[j]]:<20s} {nv[j]:.3f}")
            lines.append(f"{r['name']},{j + 1},{r['var'][j]:.6f},{IRREP_LONG[ci[j]]},{cv[j]:.6f},"
                         f"{IRREP_LONG[ni[j]]},{nv[j]:.6f}")
        print(f"  column mean |cos|: closest = {cv.mean():.3f}   no-repeat = {nv.mean():.3f}")
        print(f"  irreps used by 'closest': {len(set(ci))} of 7")
        print(f"  [{rule}] random-vector null: mean {r['null_mean']:.3f}, "
              f"P(null >= observed) = {r['p_random']:.4f}")
        a, n = r["perm_score"]
        print(f"  [{rule}] relabelings scoring higher: {a} of {n} distinct labelings")
        print(f"  structured invariant fraction of Gram matrix = {r['frac']:.3f} "
              f"(random-vector mean {r['null_frac_mean']:.3f}, P = {r['p_random_frac']:.4f})")
        a, n = r["perm_frac"]
        print(f"      relabelings with a higher fraction: {a} of {n} distinct labelings")
    with open(f"{path}.csv", "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[],
                    help="NAME=PATH (txt/vec/zip/bin), or one of: " + ", ".join(KNOWN) + ". Repeatable.")
    ap.add_argument("--assign", choices=["closest", "norepeat"], default="closest")
    ap.add_argument("--out", default="analogy_irreps", help="output prefix")
    ap.add_argument("--cache", default=".analogy_vec_cache", help="where the 8 vectors per model are cached")
    args = ap.parse_args()

    specs = args.model or DEFAULT_MODELS
    results = []
    for spec in specs:
        if "=" in spec:
            name, source = spec.split("=", 1)
        else:
            source = spec
            name = KNOWN[spec][1] if spec in KNOWN else os.path.basename(spec)
        print(f"loading {name}", file=sys.stderr)
        X = load_vectors(source, args.cache)
        results.append(analyse(name, X, args.assign))

    report(results, args.assign, args.out)
    draw(results, args.assign, args.out)
    print(f"\nwrote {args.out}.png, {args.out}.pdf, {args.out}.csv")


if __name__ == "__main__":
    main()