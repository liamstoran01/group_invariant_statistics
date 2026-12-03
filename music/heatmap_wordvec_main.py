"""
heatmap_wordvec_main.py
-----------------------
Two figures that reuse the cyclic four-panel music layout and the
trained Bach Word2Vec / GloVe embeddings (wordvec_cache/).

  1. Same four-panel cyclic figure as heatmap_chordbert_cyclic.py, but
     the Bach M* eigenplane is replaced by Word2Vec PC1–PC2 vs the
     leading D12 theory mode (rotation only, no isotropic scale).
     ChordBERT E5 is unchanged.
  2. One row of four circle-of-fifths overlays: Bach M* eigenplane
     ("Spectral embeddings"), Word2Vec (no scale), GloVe (isotropic
     plot scale), ChordBERT E5.

Writes:
  heatmap_chordbert_word2vec.pdf/.png
  fifths_bach_word2vec_glove.pdf/.png

Usage:  python3 heatmap_wordvec_main.py
            [--sequences chord_sequences_full.json] [--window 3]
            [--grams chordbert_grams.npz] [--layer 3]
            [--out-four heatmap_chordbert_word2vec.pdf]
            [--out-row fifths_bach_word2vec_glove.pdf]
"""
import argparse
import json
import os

import numpy as np

import chordlib as cl
import heatmap_chordbert as hcb
import heatmap_theory as fht
import heatmap_wordvecs as hwv
import triad_colors as tc


def _save(fig, path, plt):
    pdf = path if path.lower().endswith(".pdf") else path + ".pdf"
    png = pdf[:-4] + ".png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"saved -> {pdf}")
    print(f"saved -> {png}")


def _load_pos(path):
    if path and os.path.exists(path):
        return json.load(open(path))
    return {}


def _apply_pack(texts, E, saved, src_panel, name, adjust_text, src_path):
    """Copy data-coord labels from sidecar panel `src_panel` onto this pack.

    Figure layouts differ (2-panel editor vs 4-panel vs 1x3), but theory_panel
    / chordbert_e5_panel store Text in data coords, so a dragged Word2Vec
    label from wordvec_planes.json panel 0 can be reused wherever that
    same empirical plane is drawn.
    """
    if hcb._panel_saved_usable(saved, src_panel, E):
        n = hcb._apply_panel_positions(texts, saved, src_panel)
        print(f"{name}: loaded {n} labels from {src_path} panel {src_panel}")
        return
    print(f"{name}: no usable labels in {src_path} panel {src_panel}; "
          f"adjustText")
    adjust_text(
        texts, x=E[:, 0], y=E[:, 1], ax=texts[0].axes,
        force_text=(0.5, 0.5), force_static=(0.2, 0.2),
        force_explode=(0.0, 0.0), expand=(1.2, 1.2),
        ensure_inside_axes=True,
    )


def bach_plane(M):
    lam_e, V_e = cl.embedding_modes(M, k=2)
    Emp = V_e * np.sqrt(np.clip(lam_e, 0, None))
    r, lam, V = cl.theory_modes(M)[0]
    Th = np.column_stack([np.sqrt(max(lam, 0)) * V[:, a]
                          for a in range(V.shape[1])])
    R, _ = cl.procrustes(Emp, Th)
    Th = Th @ R
    mean, med, mn = hcb.chord_cosines(Emp, Th)
    print(f"Bach plane-1 [{r}] 2D Procrustes; theory lam {lam:+.2f}; "
          f"empirical {np.round(lam_e, 2)}")
    print(f"Bach chord cos: mean {mean:.3f}, median {med:.3f}, min {mn:.3f}")
    return Emp, Th


def draw_four_panel(M, M_sym, Emp_w, Th_w, E_cb, T_cb, adjust_text, plt,
                    pos_w2v=None, pos_cb=None):
    fig = plt.figure(figsize=(22, 6.8))
    gs = fig.add_gridspec(2, 4, height_ratios=[0.03, 1.0],
                          width_ratios=[1.15, 1.15, 0.90, 0.90],
                          hspace=0.01, wspace=0.26,
                          left=0.04, right=0.98, top=0.94, bottom=0.10)
    ax_ta = fig.add_subplot(gs[0, 0:2])
    ax_tb = fig.add_subplot(gs[0, 2:4])
    ax_ta.axis("off")
    ax_tb.axis("off")
    ax_ta.set_title("(a)  Statistical Invariance Holds", fontsize=26,
                    pad=0, x=0.46)
    ax_tb.set_title("(b)  Dihedral Irreps Follow", fontsize=26, pad=0)

    ax0 = fig.add_subplot(gs[1, 0])
    ax1 = fig.add_subplot(gs[1, 1])
    ax2 = fig.add_subplot(gs[1, 2])
    ax3 = fig.add_subplot(gs[1, 3])

    vmax = np.percentile(np.abs(M), 98)
    im = fht.heatmap_panel(ax0, M, r"$\mathrm{M}^\star$", vmax,
                           show_ylabels=True, cmap="RdBu_r")
    fht.heatmap_panel(ax1, M_sym, r"$\Pi_{\mathrm{T/I}}\,\mathrm{M}^\star$",
                      vmax, show_ylabels=False, cmap="RdBu_r")
    cbar = fig.colorbar(im, ax=[ax0, ax1], fraction=0.042, pad=0.055)
    cbar.ax.tick_params(labelsize=16)

    packs = [
        fht.theory_panel(ax2, Emp_w, Th_w, 0),
        hcb.chordbert_e5_panel(ax3, E_cb, T_cb),
    ]
    ax2.set_title("Word2Vec", fontsize=20, pad=12)
    for texts, _ in packs:
        tc.color_overlay(texts[0].axes, texts)

    fig.canvas.draw()
    b2, b3 = ax2.get_position(), ax3.get_position()
    fig.legend(handles=tc.legend_handles(), fontsize=20,
               bbox_to_anchor=(0.5 * (b2.x0 + b3.x1), b2.y0 - 0.045),
               **tc.legend_kwargs())
    fig.canvas.draw()
    # Word2Vec: panel 0 of wordvec_planes.json. ChordBERT: panel 1 of
    # the original Bach+ChordBERT sidecar (panel 0 there is Bach).
    _apply_pack(packs[0][0], packs[0][1], _load_pos(pos_w2v), 0,
                "four-panel Word2Vec", adjust_text, pos_w2v)
    _apply_pack(packs[1][0], packs[1][1], _load_pos(pos_cb), 1,
                "four-panel ChordBERT", adjust_text, pos_cb)
    return fig


def draw_fifths_row(Emp_b, Th_b, Emp_w, Th_w, Emp_g, Th_g, E_cb, T_cb,
                    adjust_text, plt, pos_cb=None, pos_w2v=None):
    fig, axes = plt.subplots(1, 4, figsize=(22.4, 6.4))
    fig.subplots_adjust(left=0.04, right=0.99, top=0.88, bottom=0.20,
                        wspace=0.18)
    packs = [
        fht.theory_panel(axes[0], Emp_b, Th_b, 0),
        fht.theory_panel(axes[1], Emp_w, Th_w, 0),
        fht.theory_panel(axes[2], Emp_g, Th_g, 0),
        hcb.chordbert_e5_panel(axes[3], E_cb, T_cb, title="ChordBERT"),
    ]
    for ax, title in zip(axes, ("Spectral embeddings", "Word2Vec",
                                 "GloVe", "ChordBERT")):
        ax.set_title(title, fontsize=26, pad=12)
        ax.xaxis.label.set_fontsize(24)
        ax.yaxis.label.set_fontsize(24)
    for texts, _ in packs:
        tc.color_overlay(texts[0].axes, texts)
        for t in texts:
            t.set_fontsize(26)
    fig.canvas.draw()
    b0, b3 = axes[0].get_position(), axes[3].get_position()
    fig.legend(handles=tc.legend_handles(), fontsize=22,
               bbox_to_anchor=(0.5 * (b0.x0 + b3.x1), b0.y0 - 0.04),
               **tc.legend_kwargs())
    fig.canvas.draw()
    # Spectral = original Bach panel 0. Word2Vec / GloVe = wordvec_planes
    # panels 0 and 1. ChordBERT = original Bach+ChordBERT sidecar panel 1.
    # Do not reuse a single sidecar index-for-index.
    _apply_pack(packs[0][0], packs[0][1], _load_pos(pos_cb), 0,
                "row Spectral embeddings", adjust_text, pos_cb)
    _apply_pack(packs[1][0], packs[1][1], _load_pos(pos_w2v), 0,
                "row Word2Vec", adjust_text, pos_w2v)
    _apply_pack(packs[2][0], packs[2][1], _load_pos(pos_w2v), 1,
                "row GloVe", adjust_text, pos_w2v)
    _apply_pack(packs[3][0], packs[3][1], _load_pos(pos_cb), 1,
                "row ChordBERT", adjust_text, pos_cb)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", default="chord_sequences_full.json")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--grams", default="chordbert_grams.npz")
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--e5_modes", default="1,2")
    ap.add_argument("--dim", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--glove-max-iter", type=int, default=2000)
    ap.add_argument("--glove-tol", type=float, default=1e-3)
    ap.add_argument("--glove-patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--out-four", default="heatmap_chordbert_word2vec.pdf")
    ap.add_argument("--out-row", default="fifths_bach_word2vec_glove.pdf")
    ap.add_argument("--positions-chordbert", default=hcb.DEFAULT_POS,
                    help="Bach + ChordBERT drag JSON "
                         f"(default: {hcb.DEFAULT_POS})")
    ap.add_argument("--positions-wordvec", default=hwv.DEFAULT_POS,
                    help="Word2Vec + GloVe drag JSON "
                         f"(default: {hwv.DEFAULT_POS})")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from adjustText import adjust_text

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 14,
    })

    if not os.path.exists(args.sequences):
        raise SystemExit(
            f"missing {args.sequences}; run extract_chords.py --vocab full")

    seqs = json.load(open(args.sequences))
    M_full, kept = cl.mstar(seqs, window=args.window)
    M = cl.triad_block(M_full, kept)
    M_sym = cl.reynolds(M)
    print(f"sequences: {args.sequences}  "
          f"({len(kept)} token types in statistics)")
    print(f"D12 homogeneity R^2: {cl.r2(M, cl.d12_labels()):.3f}")

    Emp_b, Th_b = bach_plane(M)

    paths = hwv._cache_paths(args.sequences, args.window, args.dim, args.seed,
                             args.epochs, args.glove_max_iter)
    X_w = hwv._load_or_train(
        paths["w2v"],
        lambda: hwv.train_word2vec(seqs, args.window, args.dim, args.epochs,
                                   args.seed),
        args.refresh_cache, "Word2Vec")
    X_g = hwv._load_or_train(
        paths["glove"],
        lambda: hwv.train_glove(seqs, args.window, args.dim, args.seed,
                                max_iter=args.glove_max_iter,
                                tol=args.glove_tol,
                                patience=args.glove_patience),
        args.refresh_cache, "GloVe")
    Emp_w, Th_w = hwv.fit_plane("Word2Vec", X_w, M, scale_plot=False)
    Emp_g, Th_g = hwv.fit_plane("GloVe", X_g, M, scale_plot=True)
    for name, X, Th in (("Word2Vec", X_w, Th_w), ("GloVe", X_g, Th_g)):
        mu, p95 = hwv.cosine_permutation_null(X, Th, n=500, seed=0)
        print(f"{name} chord-label null (500 shuffles): "
              f"mean {mu:.3f}  95% {p95:.3f}")

    e5_modes = [int(x) for x in args.e5_modes.split(",")]
    if not os.path.exists(args.grams):
        raise SystemExit(
            f"missing {args.grams}; run chordbert_dihedral.py first "
            f"(or pass an existing --grams path)")
    cb, _ = hcb.load_chordbert_row(args.grams, args.layer, e5_modes=e5_modes)
    cb_mean, cb_med, cb_min = hcb.chord_cosines(cb["E5_emp"], cb["E5_th"])
    print(f"ChordBERT L{args.layer} chord cos: mean {cb_mean:.3f}, "
          f"median {cb_med:.3f}, min {cb_min:.3f}")

    print(f"ChordBERT/Bach labels: {args.positions_chordbert}")
    print(f"Word2Vec/GloVe labels: {args.positions_wordvec}")
    fig4 = draw_four_panel(M, M_sym, Emp_w, Th_w, cb["E5_emp"], cb["E5_th"],
                           adjust_text, plt,
                           pos_w2v=args.positions_wordvec,
                           pos_cb=args.positions_chordbert)
    _save(fig4, args.out_four, plt)

    fig3 = draw_fifths_row(Emp_b, Th_b, Emp_w, Th_w, Emp_g, Th_g,
                           cb["E5_emp"], cb["E5_th"],
                           adjust_text, plt,
                           pos_cb=args.positions_chordbert,
                           pos_w2v=args.positions_wordvec)
    _save(fig3, args.out_row, plt)


if __name__ == "__main__":
    main()
