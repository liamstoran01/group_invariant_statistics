"""
sky_wordvec_main.py
-------------------
Two figures that reuse the celestial combo layout and the trained
star-guide Word2Vec / GloVe embeddings (wordvec_cache/).

  1. Same four-panel combo as celestial_main_figure.py, but the Books
     dipole overlay is replaced by Word2Vec (rotation only). Mistral
     Large 2 is unchanged.
  2. One row of four dipole overlays: books M* eigenmodes ("Spectral
     embeddings"), Word2Vec, GloVe, Mistral Large 2.

Writes:
  sky_kernel_overlay_word2vec.pdf/.png
  sky_spectral_word2vec_glove_llm.pdf/.png

Usage:  python3 sky_wordvec_main.py
            [--model mistrallarge123b] [--layer 72] [--nperm 300]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent

import celestial_main_figure as cmf
import sky_wordvecs as swv
from sky_overlay_harmonics import VIEWS


def _legend_handles():
    return [
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="gray", markeredgecolor="gray",
               markersize=9, label="empirical"),
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="none", markeredgecolor="gray",
               markersize=9, markeredgewidth=1.4, label="theory"),
    ]


def _show_llm(A, Ba, lon, seed=0, n_show=75):
    rng = np.random.default_rng(seed)
    n = min(n_show, A.shape[0])
    idx = rng.choice(A.shape[0], size=n, replace=False)
    return A[idx], Ba[idx], lon[idx]


def draw_combo(r, ov, lmax, A_right, Ba_right, lon_right, right_title, path):
    """celestial_main_figure combo, with the Books sphere swapped out."""
    lon_all = np.concatenate([lon_right, ov["lonL"]])
    norm = Normalize(vmin=float(lon_all.min()), vmax=float(lon_all.max()))

    fig2 = plt.figure(figsize=(20, 5.5))
    gs = fig2.add_gridspec(
        1, 4, width_ratios=[0.9, 0.12, 1.05, 2.85], wspace=0.08)
    gs_right = gs[0, 3].subgridspec(
        1, 2, width_ratios=[1.0, 0.035], wspace=0.05)
    gs_ov = gs_right[0, 0].subgridspec(1, 2, wspace=-0.08)

    ax_k = fig2.add_subplot(gs[0, 0])
    thd = np.degrees(np.arccos(cmf.sk.XQ))
    oq = np.argsort(thd)
    th, cf, cs = thd[oq], r["c_fit"][oq], r["c_std"][oq]
    ax_k.fill_between(th, cf - cs, cf + cs, color="tab:orange",
                      alpha=0.25, lw=0, zorder=1, label="±1 std. dev.")
    ax_k.plot(th, cf, "-", lw=2.2, color="darkorange", zorder=3,
              label=r"fitted kernel C(θ)")
    ax_k.set_xlabel(r"true θ (deg)")
    ax_k.set_ylabel(r"C(θ)", labelpad=-2)
    title_fs = 23
    ax_k.set_title("(a) Structural Invariance", fontsize=title_fs)
    ax_k.title.set_x(0.46)
    ax_k.set_xlim(0, 180)
    h_k, l_k = ax_k.get_legend_handles_labels()
    ax_k.legend([h_k[i] for i in (1, 0)], [l_k[i] for i in (1, 0)],
                loc="lower left", fontsize=17, frameon=True,
                framealpha=0.45, handlelength=1.4)

    nshow = len(r["modes"])
    Pm = np.array([[m[l] for l in range(1, lmax + 1)]
                   for m in r["modes"]])
    axh = fig2.add_subplot(gs[0, 2])
    im = axh.imshow(Pm, aspect="auto", cmap="viridis", vmin=0, vmax=1,
                    interpolation="nearest",
                    extent=[0.5, lmax + 0.5, nshow - 0.5, -0.5])
    axh.set_xticks(range(1, lmax + 1))
    axh.set_xticklabels([f"$\\ell$={l}" for l in range(1, lmax + 1)],
                        fontsize=21)
    axh.set_ylabel("empirical mode")
    axh.set_yticks(range(0, nshow, 2))
    axh.set_yticklabels([str(k + 1) for k in range(0, nshow, 2)],
                        fontsize=16)
    cbar_c = plt.colorbar(im, ax=axh, fraction=0.05, pad=0.02)
    cbar_c.set_label("degree purity", fontsize=19)
    cbar_c.ax.tick_params(labelsize=18)

    elev, azim = VIEWS[0]
    ax_llm = fig2.add_subplot(gs_ov[0, 0], projection="3d")
    ax_w2v = fig2.add_subplot(gs_ov[0, 1], projection="3d")
    for ax in (ax_w2v, ax_llm):
        ax.computed_zorder = False

    A_show, Ba_show, lon_show = _show_llm(ov["A_L"], ov["Ba_L"], ov["lonL"])
    cmf.draw_overlay(ax_llm, A_show, Ba_show, lon_show, norm)
    ax_llm.view_init(elev=elev, azim=azim)
    cmf.fill_overlay_frame(ax_llm, A_show, Ba_show)
    cmf.style_axes(ax_llm)
    ax_llm.set_title("Mistral Large 2", fontsize=21, pad=2)
    ax_llm.title.set_x(0.46)

    cmf.draw_overlay(ax_w2v, A_right, Ba_right, lon_right, norm)
    ax_w2v.view_init(elev=elev, azim=azim)
    cmf.fill_overlay_frame(ax_w2v, A_right, Ba_right)
    cmf.style_axes(ax_w2v)
    ax_w2v.set_title(right_title, fontsize=21, pad=2)
    ax_w2v.title.set_x(0.46)

    sm = ScalarMappable(norm=norm, cmap="hsv")
    sm.set_array([])
    cax = fig2.add_subplot(gs_right[0, 1])
    cbar = fig2.colorbar(sm, cax=cax)
    cbar.set_label("true RA (deg)", fontsize=19)
    cbar.ax.tick_params(labelsize=18)
    fig2.subplots_adjust(left=0.04, right=0.98, top=0.86, bottom=0.16)
    fig2.canvas.draw()
    renderer = fig2.canvas.get_renderer()
    bb_ta = (ax_k.title.get_window_extent(renderer)
             .transformed(fig2.transFigure.inverted()))
    title_y = 0.5 * (bb_ta.y0 + bb_ta.y1)

    bb_l = ax_llm.get_position()
    bb_w = ax_w2v.get_position()
    needed_top = title_y - 0.055
    delta = max(0.0, max(bb_l.y1, bb_w.y1) - needed_top)
    shift_down = 0.05
    for ax in (ax_llm, ax_w2v):
        pos = ax.get_position()
        ax.set_position([pos.x0, pos.y0 - shift_down,
                         pos.width, pos.height - delta])
    pos = cax.get_position()
    cax.set_position([pos.x0, pos.y0 - shift_down,
                      pos.width, pos.height - delta])
    ov_close = 0.02
    bb_l = ax_llm.get_position()
    bb_w = ax_w2v.get_position()
    ax_llm.set_position([bb_l.x0 + ov_close, bb_l.y0,
                         bb_l.width, bb_l.height])
    ax_w2v.set_position([bb_w.x0 - ov_close, bb_w.y0,
                         bb_w.width, bb_w.height])
    fig2.canvas.draw()

    b_shift = 0.04
    b_right = 0.018
    for ax in (axh, cbar_c.ax):
        pos = ax.get_position()
        ax.set_position([pos.x0 + b_right, pos.y0 - b_shift,
                         pos.width, pos.height])

    bb_heat = axh.get_position()
    x_mid_b = 0.5 * (bb_heat.x0 + bb_heat.x1)
    fig2.text(x_mid_b, title_y, "(b) Spherical Harmonics Follow",
              ha="center", va="center", fontsize=title_fs,
              transform=fig2.transFigure)
    bb_l = ax_llm.get_position()
    bb_w = ax_w2v.get_position()
    x_mid = 0.5 * (bb_l.x0 + bb_w.x1)
    fig2.text(x_mid, title_y, "(c) Spherical Structure Across Sources",
              ha="center", va="center", fontsize=title_fs,
              transform=fig2.transFigure)
    fig2.legend(handles=_legend_handles(), loc="upper center", ncol=2,
                fontsize=20, frameon=False, bbox_to_anchor=(x_mid, 0.145))
    pos = cax.get_position()
    h_ref = cbar_c.ax.get_position().height
    y0 = pos.y0 + 0.5 * (pos.height - h_ref)
    cax.set_position([pos.x0 - 0.028, y0, pos.width * 0.75, h_ref])
    cmf.save_both(fig2, str(path))
    plt.close(fig2)


def draw_row(panels, path):
    """1x4 dipole overlays: (title, A, Ba, lon) left to right."""
    lon_all = np.concatenate([p[3] for p in panels])
    norm = Normalize(vmin=float(lon_all.min()), vmax=float(lon_all.max()))
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.8),
                             subplot_kw=dict(projection="3d"))
    fig.subplots_adjust(left=0.02, right=0.90, top=0.88, bottom=0.16,
                        wspace=0.02)
    elev, azim = VIEWS[0]
    for ax, (title, A, Ba, lon) in zip(axes, panels):
        ax.computed_zorder = False
        cmf.draw_overlay(ax, A, Ba, lon, norm)
        ax.view_init(elev=elev, azim=azim)
        cmf.fill_overlay_frame(ax, A, Ba)
        cmf.style_axes(ax)
        ax.set_title(title, fontsize=25, pad=2)
        ax.title.set_x(0.46)
    fig.canvas.draw()
    p0, p3 = axes[0].get_position(), axes[-1].get_position()
    sm = ScalarMappable(norm=norm, cmap="hsv")
    sm.set_array([])
    cax = fig.add_axes([p3.x1 + 0.015, p3.y0, 0.012, p3.height])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("true RA (deg)", fontsize=18)
    cbar.ax.tick_params(labelsize=16)
    fig.legend(handles=_legend_handles(), loc="upper center", ncol=2,
               fontsize=22, frameon=False,
               bbox_to_anchor=(0.5 * (p0.x0 + p3.x1), p0.y0 - 0.02),
               bbox_transform=fig.transFigure)
    cmf.save_both(fig, str(path))
    plt.close(fig)


def main():
    os.chdir(HERE)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mistrallarge123b")
    ap.add_argument("--lmax", type=int, default=4)
    ap.add_argument("--layer", type=int, default=72)
    ap.add_argument("--no-pin", action="store_true")
    ap.add_argument("--nperm", type=int, default=300)
    ap.add_argument("--dim", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--show-peacock", action="store_true",
                    help="include Peacock in Word2Vec/GloVe drawings "
                         "(default: hide it; scores use the full keep-set)")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--out-combo", default="sky_kernel_overlay_word2vec.pdf")
    ap.add_argument("--out-row", default="sky_spectral_word2vec_glove_llm.pdf")
    args = ap.parse_args()

    plt.rcParams.update({
        "axes.titlesize": 21,
        "axes.labelsize": 19,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    sweep, best, r = cmf.compute_battery(args.model, args.lmax)
    ov = cmf.compute_overlay(args.model, args.layer, args.no_pin, args.nperm)
    wv = swv.compute_wordvec_overlays(
        dim=args.dim, window=args.window, epochs=args.epochs, seed=args.seed,
        nperm=args.nperm, refresh=args.refresh_cache)
    hide = () if args.show_peacock else ("peacock",)
    Aw, Baw, lon_w = swv.omit_for_plot(
        wv["Aw"], wv["Baw"], wv["lonb"], wv["names"], hide)
    Ag, Bag, lon_g = swv.omit_for_plot(
        wv["Ag"], wv["Bag"], wv["lonb"], wv["names"], hide, quiet=True)

    draw_combo(r, ov, args.lmax, Aw, Baw, lon_w,
               "Word2Vec", Path(args.out_combo))

    A_L, Ba_L, lon_L = _show_llm(ov["A_L"], ov["Ba_L"], ov["lonL"])
    draw_row([
        ("Spectral embeddings", ov["A_b"], ov["Ba_b"], ov["lonb"]),
        ("Word2Vec", Aw, Baw, lon_w),
        ("GloVe", Ag, Bag, lon_g),
        ("Mistral Large 2", A_L, Ba_L, lon_L),
    ], Path(args.out_row))


if __name__ == "__main__":
    main()
