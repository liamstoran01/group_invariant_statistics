"""
Four-panel cube figure with FastText in place of the corpus "word
embedding" overlay, plus a 1x4 Walsh appendix
(Spectral embeddings | FastText | GloVe | Qwen).

Reuses cube3_corpus_llm drawing and caches; FastText vectors come from
new_models.load_vectors("fasttext_crawl"). Does not modify the original
cube3_corpus_llm figure.

Usage (from analogies/):
  python3 cube3_fasttext_main.py --text ../months/fil9.txt --window 10 \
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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cube3_corpus_llm as c3
import new_models as nm
from cube_case import WORDS as CUBE_WORDS

_ORDER = list(CUBE_WORDS)
_TARGETS = [CUBE_WORDS[p] for p in _ORDER]
_PTS = np.array(_ORDER)
_FTITLE = "FastText"


def _load_static(source: str, cache_dir: Path) -> np.ndarray:
    X = nm.load_vectors(source, str(cache_dir))
    if list(nm.WORDS) != list(_TARGETS):
        X = np.stack([X[nm.WORDS.index(w)] for w in _TARGETS])
    return X


def _print_match(title, names, ovls):
    print(f"\n=== {title} Walsh  (g=0, n=1, r=2) ===")
    for nm, ov in zip(names, ovls):
        print(f"  {nm.replace('n', 'p'):>3}  {c3.subset_label(nm):>16}  {ov:.3f}")
    print(f"  mean |cos| = {float(np.mean(np.abs(ovls))):.3f}")


def _overlay_legend(fig, ax_left, ax_right, y_off=-0.14, fontsize=22):
    p0, p1 = ax_left.get_position(), ax_right.get_position()
    h_emp = Line2D([0], [0], marker="s", color="none",
                   markerfacecolor="0.35", markeredgecolor="none", ms=16)
    h_th = Line2D([0], [0], marker="s", color="none",
                  markerfacecolor="none", markeredgecolor="0.35",
                  markeredgewidth=2.6, ms=18)
    fig.legend([h_emp, h_th], ["empirical", "theory"],
               loc="upper center", ncol=2, fontsize=fontsize, frameon=False,
               bbox_to_anchor=(0.5 * (p0.x0 + p1.x1), p0.y0 + y_off),
               bbox_transform=fig.transFigure)


def draw_four(Mc, Rc, Emp_ft, Th_ft, names_ft, ovls_ft,
              Emp_q, Th_q, names_q, ovls_q, path: Path):
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "font.size": 20, "axes.titlesize": 24, "axes.labelsize": 22,
        "xtick.labelsize": 20, "ytick.labelsize": 20, "legend.fontsize": 20,
    })
    tick_fs, title_fs, section_fs = 20, 24, 24
    cmap_m, cmap_b = plt.colormaps["berlin"], plt.cm.RdBu_r
    fig = plt.figure(figsize=(21.8, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.14, 1.0], hspace=0.06,
                          wspace=0.18, left=0.06, right=0.98,
                          top=0.90, bottom=0.26)
    ax_ta = fig.add_subplot(gs[0, 0])
    ax_tb = fig.add_subplot(gs[0, 1])
    ax_ta.axis("off")
    ax_tb.axis("off")
    ax_ta.set_title("(a) Statistical Invariance Holds", fontsize=section_fs, pad=0)
    ax_tb.set_title("(b) Boolean Irreps Follow", fontsize=section_fs, pad=0)
    gs_a = gs[1, 0].subgridspec(1, 2, wspace=0.05)
    gs_b = gs[1, 1].subgridspec(1, 2, wspace=0.05)
    ax = [fig.add_subplot(gs_a[0]), fig.add_subplot(gs_a[1]),
          fig.add_subplot(gs_b[0]), fig.add_subplot(gs_b[1])]
    vmax = float(np.max(np.abs(Mc)))
    c3.draw_matrix(ax[0], Mc, _TARGETS, vmax, cmap_m,
                   r"$\mathrm{PM}^{\!\star}\!\mathrm{P}$",
                   tick_fs=tick_fs, title_fs=title_fs)
    im = c3.draw_matrix(ax[1], Rc, _TARGETS, vmax, cmap_m,
                        r"$\Pi_{\mathbb{Z}_2^3}\,\mathrm{PM}^{\!\star}\!\mathrm{P}$",
                        ytick=False, tick_fs=tick_fs, title_fs=title_fs)
    vm = max(float(np.max(np.abs(np.stack([Emp_ft, Th_ft, Emp_q, Th_q])))), 1e-12)
    norm = Normalize(vmin=-vm, vmax=vm)
    names_ft_s = [c3.subset_label(nm) for nm in names_ft]
    names_q_s = [c3.subset_label(nm) for nm in names_q]
    c3.draw_overlay(ax[2], Emp_ft, Th_ft, names_ft_s, ovls_ft, _TARGETS,
                    norm, cmap_b, _FTITLE, xlabel=False, show_overlap=False,
                    tick_fs=tick_fs, title_fs=title_fs, xtick_fs=20, xrot=45)
    c3.draw_overlay(ax[3], Emp_q, Th_q, names_q_s, ovls_q, _TARGETS,
                    norm, cmap_b, "Qwen", ytick=False, xlabel=False,
                    show_overlap=False, tick_fs=tick_fs, title_fs=title_fs,
                    xtick_fs=20, xrot=45)
    cbar1 = fig.colorbar(im, ax=ax[:2], fraction=0.046, pad=0.04)
    cbar1.ax.tick_params(labelsize=20)
    sm = ScalarMappable(norm=norm, cmap=cmap_b)
    sm.set_array([])
    cbar2 = fig.colorbar(sm, ax=ax[2:], fraction=0.046, pad=0.04)
    cbar2.ax.tick_params(labelsize=20)
    fig.canvas.draw()
    _overlay_legend(fig, ax[2], ax[3], y_off=-0.14)
    fig.savefig(f"{path}.pdf", bbox_inches="tight")
    fig.savefig(f"{path}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}.pdf / {path}.png")


def draw_row(Emp_s, Th_s, names_s, ovls_s,
             Emp_ft, Th_ft, names_ft, ovls_ft,
             Emp_g, Th_g, names_g, ovls_g,
             Emp_q, Th_q, names_q, ovls_q, path: Path):
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "dejavusans",
        "font.size": 26, "axes.titlesize": 32, "axes.labelsize": 28,
        "xtick.labelsize": 26, "ytick.labelsize": 26, "legend.fontsize": 28,
    })
    tick_fs, title_fs = 26, 32
    cmap = plt.cm.RdBu_r
    vm = max(float(np.max(np.abs(np.stack(
        [Emp_s, Th_s, Emp_ft, Th_ft, Emp_g, Th_g, Emp_q, Th_q])))), 1e-12)
    norm = Normalize(vmin=-vm, vmax=vm)
    fig, ax = plt.subplots(1, 4, figsize=(22.0, 8.6))
    panels = [
        (Emp_s, Th_s, names_s, ovls_s, "Spectral embeddings", True),
        (Emp_ft, Th_ft, names_ft, ovls_ft, _FTITLE, False),
        (Emp_g, Th_g, names_g, ovls_g, "GloVe", False),
        (Emp_q, Th_q, names_q, ovls_q, "Qwen", False),
    ]
    for i, (E, Th, names, ovls, title, ytick) in enumerate(panels):
        names_lab = [c3.subset_label(nm) for nm in names]
        c3.draw_overlay(ax[i], E, Th, names_lab, ovls, _TARGETS,
                        norm, cmap, title, ytick=ytick, xlabel=False,
                        show_overlap=False, tick_fs=tick_fs, title_fs=title_fs,
                        xtick_fs=26, xrot=45)
    fig.subplots_adjust(left=0.09, right=0.90, top=0.88, bottom=0.30, wspace=0.10)
    fig.canvas.draw()
    p1 = ax[-1].get_position()
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([p1.x1 + 0.02, p1.y0, 0.02, p1.height])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.ax.tick_params(labelsize=24)
    _overlay_legend(fig, ax[0], ax[-1], y_off=-0.16, fontsize=28)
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
    ap.add_argument("--out4", default="cube3_fasttext_qwen")
    ap.add_argument("--out3", default="walsh_spectral_fasttext_qwen")
    ap.add_argument("--ft-cache", default=".analogy_vec_cache")
    args = ap.parse_args()
    if not (args.demo or args.wiki or args.text):
        raise SystemExit("provide --demo, --wiki, or --text")

    Mc = c3.corpus_mstar(args, _TARGETS)
    Rc, r2c = c3.reynolds(Mc, _PTS)
    print(f"corpus invariance R^2 = {r2c:.3f}")
    Emp_s, Th_s, names_s, ovls_s = c3.match_walsh(Mc, _PTS)

    cache = Path(args.ft_cache)
    X_ft = _load_static("fasttext_crawl", cache)
    Emp_ft, Th_ft, names_ft, ovls_ft = c3.match_walsh(
        c3.gram_from_vectors(X_ft), _PTS)
    X_g = _load_static("glove840B", cache)
    Emp_g, Th_g, names_g, ovls_g = c3.match_walsh(
        c3.gram_from_vectors(X_g), _PTS)

    llm_args = types.SimpleNamespace(
        mock=False, model=args.model, layer=args.layer,
        refresh_cache=args.refresh_cache,
    )
    Xl, layer, _ = c3.llm_vectors(llm_args, _TARGETS, _PTS, args.out4)
    Emp_q, Th_q, names_q, ovls_q = c3.match_walsh(
        c3.gram_from_vectors(Xl), _PTS)
    print(f"LLM layer {layer}")

    _print_match("spectral (fil9 M*)", names_s, ovls_s)
    _print_match(_FTITLE, names_ft, ovls_ft)
    _print_match("GloVe", names_g, ovls_g)
    _print_match("Qwen", names_q, ovls_q)

    draw_four(Mc, Rc, Emp_ft, Th_ft, names_ft, ovls_ft,
              Emp_q, Th_q, names_q, ovls_q, Path(args.out4))
    draw_row(Emp_s, Th_s, names_s, ovls_s,
             Emp_ft, Th_ft, names_ft, ovls_ft,
             Emp_g, Th_g, names_g, ovls_g,
             Emp_q, Th_q, names_q, ovls_q, Path(args.out3))


if __name__ == "__main__":
    main()
