"""
heatmap_chordbert_cyclic.py
---------------------------
Same four-panel layout as heatmap_chordbert.py (raw M* | averaged M_sym |
Bach theory plane | ChordBERT E5), but majors/minors use the cyclic red /
blue shade wheels in triad_colors.py: labels match the points, and the
legend shows the full cycles.

The original fixed tab:red / tab:blue figure is unchanged
(heatmap_chordbert.py). Label placements reuse
label_positions_heatmap_chordbert.json.

Usage:  python3 heatmap_chordbert_cyclic.py
            [--sequences chord_sequences_full.json]
            [--grams chordbert_grams.npz] [--layer 3]
            [--out heatmap_chordbert_cyclic.pdf]
            [--positions label_positions_heatmap_chordbert.json]
"""
import argparse
import json
import os

import numpy as np

import chordlib as cl
import heatmap_chordbert as hcb
import heatmap_theory as fht
import triad_colors as tc

DEFAULT_POS = hcb.DEFAULT_POS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", default="chord_sequences_full.json")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--grams", default="chordbert_grams.npz")
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--e5_modes", default="1,2")
    ap.add_argument("--out", default="heatmap_chordbert_cyclic.pdf")
    ap.add_argument("--positions", default=None,
                    help="JSON for Bach + ChordBERT labels "
                         f"(default: {DEFAULT_POS})")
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

    seqs = json.load(open(args.sequences))
    M_full, kept = cl.mstar(seqs, window=args.window)
    M = cl.triad_block(M_full, kept)
    M_sym = cl.reynolds(M)
    print(f"sequences: {args.sequences}  "
          f"({len(kept)} token types in statistics)")
    print(f"D12 homogeneity R^2: {cl.r2(M, cl.d12_labels()):.3f}")

    lam_e, V_e = cl.embedding_modes(M, k=2)
    Emp = V_e * np.sqrt(np.clip(lam_e, 0, None))
    r, lam, V = cl.theory_modes(M)[0]
    Th = np.column_stack([np.sqrt(max(lam, 0)) * V[:, a]
                          for a in range(V.shape[1])])
    R, _ = cl.procrustes(Emp, Th)
    Th = Th @ R
    bach_mean, bach_med, bach_min = hcb.chord_cosines(Emp, Th)
    print(f"Bach plane-1 [{r}] 2D Procrustes; theory lam {lam:+.2f}; "
          f"empirical {np.round(lam_e, 2)}")
    print(f"Bach chord cos: mean {bach_mean:.3f}, median {bach_med:.3f}, "
          f"min {bach_min:.3f}")
    pos_path = args.positions or DEFAULT_POS
    print(f"label positions file: {pos_path}")

    e5_modes = [int(x) for x in args.e5_modes.split(",")]
    if not os.path.exists(args.grams):
        raise SystemExit(
            f"missing {args.grams}; run chordbert_dihedral.py first "
            f"(or pass an existing --grams path)")
    cb, _ = hcb.load_chordbert_row(args.grams, args.layer, e5_modes=e5_modes)
    cb_mean, cb_med, cb_min = hcb.chord_cosines(cb["E5_emp"], cb["E5_th"])
    print(f"ChordBERT L{args.layer} chord cos: mean {cb_mean:.3f}, "
          f"median {cb_med:.3f}, min {cb_min:.3f}")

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
                           show_ylabels=True)
    fht.heatmap_panel(ax1, M_sym, r"$\Pi_{\mathrm{T/I}}\,\mathrm{M}^\star$",
                      vmax, show_ylabels=False)
    cbar = fig.colorbar(im, ax=[ax0, ax1], fraction=0.042, pad=0.055)
    cbar.ax.tick_params(labelsize=16)

    packs = [
        fht.theory_panel(ax2, Emp, Th, 0),
        hcb.chordbert_e5_panel(ax3, cb["E5_emp"], cb["E5_th"]),
    ]
    ax2.set_title("Bach", fontsize=20, pad=12)
    for texts, _ in packs:
        tc.color_overlay(texts[0].axes, texts)

    fig.canvas.draw()
    b2, b3 = ax2.get_position(), ax3.get_position()
    fig.legend(handles=tc.legend_handles(), fontsize=20,
               bbox_to_anchor=(0.5 * (b2.x0 + b3.x1), b2.y0 - 0.045),
               **tc.legend_kwargs())

    fig.canvas.draw()
    if os.path.exists(pos_path):
        fht.apply_saved_positions(packs, pos_path)
    else:
        for texts, E in packs:
            adjust_text(
                texts, x=E[:, 0], y=E[:, 1], ax=texts[0].axes,
                force_text=(0.5, 0.5), force_static=(0.2, 0.2),
                force_explode=(0.0, 0.0), expand=(1.2, 1.2),
                ensure_inside_axes=True,
            )

    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.04)
    print(f"saved -> {args.out}")
    png_out = (args.out[:-4] + ".png" if args.out.lower().endswith(".pdf")
               else args.out + ".png")
    if png_out != args.out:
        fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.04)
        print(f"saved -> {png_out}")


if __name__ == "__main__":
    main()
