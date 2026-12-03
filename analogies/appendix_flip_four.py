"""
appendix_flip_four.py
---------------------
King → kings : man → men flip test for all four analogy sources:
Spectral embeddings (fil9 M*), FastText, GloVe, Qwen.

Same coloring as appendix_cube_figures.figure_plural_corpus_llm
(enemy irreps crimson, theoretically-zero grey, otherwise steelblue).
Does not overwrite the original two-panel king_kings figure.

Usage (from analogies/):
  python3 appendix_flip_four.py --text ../months/fil9.txt --window 10 \
      --model Qwen/Qwen2.5-1.5B --layer 19
"""
from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import appendix_cube_figures as acf
import cube3_corpus_llm as c3
import new_models as nm

_ORDER = list(acf.WORDS)
_TARGETS = [acf.WORDS[p] for p in _ORDER]
_PTS = np.array(_ORDER)


def _load_static(source, cache_dir):
    X = nm.load_vectors(source, str(cache_dir))
    if list(nm.WORDS) != list(_TARGETS):
        X = np.stack([X[nm.WORDS.index(w)] for w in _TARGETS])
    return X


def draw_four(panels, path: Path):
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "font.size": 24, "axes.titlesize": 28, "axes.labelsize": 26,
        "xtick.labelsize": 22, "ytick.labelsize": 22,
    })
    enemies = ("nr", "gnr")
    nulls = ("g", "r", "gr")
    title = (r"$d_1 = W_{\mathrm{kings}} - W_{\mathrm{king}},"
             r"\quad d_2 = W_{\mathrm{men}} - W_{\mathrm{man}}$")
    fig, ax = plt.subplots(1, 4, figsize=(20.0, 7.4),
                           gridspec_kw={"wspace": 0.28})
    for a, (sub, M) in zip(ax, panels):
        names, wv = acf.analogy_coords(M, _PTS, _TARGETS)
        d1 = wv(1, -1, 1) - wv(1, 1, 1)
        d2 = wv(1, -1, -1) - wv(1, 1, -1)
        prods = d1 * d2
        acf.draw_flip(a, names, prods, enemies, sub, nulls=nulls,
                      tick_fs=22, title_fs=28)
        flip = float(sum(p for p in prods if p < 0))
        pos = float(sum(p for p in prods if p > 0))
        print(f"  {sub}: flip mass {flip:+.2f} vs friendly {pos:+.2f}")
        a.tick_params(axis="y", labelsize=22)
    ax[0].set_ylabel(r"$d_1[k]\,d_2[k]$", fontsize=26)
    fig.suptitle(title, fontsize=28, y=1.02)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.30)
    fig.canvas.draw()
    p0, p1 = ax[0].get_position(), ax[-1].get_position()
    fig.legend(
        handles=[
            Patch(facecolor="steelblue", edgecolor="none",
                  label=r"theoretically $>0$"),
            Patch(facecolor="crimson", edgecolor="none",
                  label=r"theoretically $<0$"),
            Patch(facecolor="0.72", edgecolor="none",
                  label=r"theoretically $=0$"),
        ],
        loc="upper center", ncol=3, fontsize=22, frameon=False,
        bbox_to_anchor=(0.5 * (p0.x0 + p1.x1), p0.y0 - 0.16),
        bbox_transform=fig.transFigure,
        handlelength=0.9, columnspacing=1.4,
    )
    fig.savefig(f"{path}.pdf", bbox_inches="tight")
    fig.savefig(f"{path}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}.pdf / {path}.png")


def main():
    os.chdir(HERE)
    default_text = []
    for cand in (HERE.parent / "months" / "fil9.txt", HERE / "fil9"):
        if cand.exists():
            default_text = [str(cand)]
            break
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", nargs="*", default=default_text)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--wiki")
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--layer", type=int, default=19)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--ft-cache", default=".analogy_vec_cache")
    ap.add_argument("--out", default="appendix_cube_fil9_king_kings_four")
    args = ap.parse_args()
    if not (args.demo or args.wiki or args.text):
        raise SystemExit("provide --demo, --wiki, or --text")

    Mc = c3.corpus_mstar(args, _TARGETS)
    cache = Path(args.ft_cache)
    M_ft = c3.gram_from_vectors(_load_static("fasttext_crawl", cache))
    M_g = c3.gram_from_vectors(_load_static("glove840B", cache))
    llm_args = types.SimpleNamespace(
        mock=False, model=args.model, layer=args.layer,
        refresh_cache=args.refresh_cache,
    )
    Xl, layer, _ = c3.llm_vectors(llm_args, _TARGETS, _PTS, args.out)
    M_q = c3.gram_from_vectors(Xl)
    print(f"LLM layer {layer}")

    draw_four([
        ("Spectral embeddings", Mc),
        ("FastText", M_ft),
        ("GloVe", M_g),
        ("Qwen", M_q),
    ], Path(args.out))


if __name__ == "__main__":
    main()
