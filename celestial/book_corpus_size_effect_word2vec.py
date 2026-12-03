"""
book_corpus_size_effect_word2vec.py
-----------------------------------
Same Poisson size-effect curve as book_corpus_size_effect.py, but the
observed x1 marker is the trained book-corpus Word2Vec dipole mean
cosine (not books M*).

Does not overwrite book_corpus_size_effect.pdf/.png.

Usage: python3 book_corpus_size_effect_word2vec.py [--n-sims 1000]
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

import skylib as sk
import sky_wordvecs as swv
from sky_overlay_harmonics import fixed_slice

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def weighted_modes_signed(M, sw, k=None):
    lam, U = sk.weighted_modes(M, sw, k=None)
    o = np.argsort(-lam)
    if k is not None:
        o = o[:k]
    return lam[o], U[:, o]


def word2vec_dipole_mean(dim=50, window=None, epochs=100, seed=0):
    """Mean per-object dipole cosine for cached book Word2Vec (full keep-set)."""
    if window is None:
        window = sk.WINDOW
    names, lat, lon, streams, canon = sk.corpus_stream()
    keep, _, _, ntok = sk.corpus_mstar(names, streams, canon)
    xyzb = sk.unit_vectors(lat[keep], lon[keep])
    wb, _ = sk.density_weights(xyzb)
    swb = np.sqrt(wb)[:, None]
    paths = swv._cache_paths(dim, window, seed, epochs)
    if not paths["w2v"].is_file():
        raise SystemExit(
            f"missing {paths['w2v']}; run sky_wordvecs.py once to train")
    voc_w, Xw_all = swv._load_emb(paths["w2v"])
    Xw = swv.object_matrix(voc_w, Xw_all, names, keep, canon)
    lam, U = swv.gram_modes(Xw, swb, 12)
    _, _, cm, cmed = fixed_slice(U, lam, swb, slice(0, 3), xyzb, scale=False)
    print(f"Word2Vec dipole (full keep-set, {len(keep)} objects, "
          f"{ntok} tokens): mean {cm:.2f}, median {cmed:.2f}")
    return cm, cmed


def main():
    os.chdir(HERE)
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-sims", type=int, default=1000,
                    help="Poisson simulations per multiplier "
                         "(default: 1000)")
    ap.add_argument("--out", default="book_corpus_size_effect_word2vec.pdf")
    args = ap.parse_args()

    names, lat, lon, streams, canon = sk.corpus_stream()
    keep, Mfull, pfull, Ntok = sk.corpus_mstar(names, streams, canon)
    xyzb = sk.unit_vectors(lat[keep], lon[keep])
    wb, cosb = sk.density_weights(xyzb)
    swb = np.sqrt(wb)[:, None]
    c_fit = sk.fit_zonal(Mfull, cosb, wb)
    Cth = sk.theory_matrix(c_fit, cosb)

    def dip_selffit(M):
        c_s = sk.fit_zonal(M, cosb, wb)
        lam_s, U_s = weighted_modes_signed(sk.theory_matrix(c_s, cosb), swb)
        lam_e, U_e = weighted_modes_signed(sk.pin_diagonal(M, c_s), swb, 12)
        E = U_e * np.sqrt(np.abs(lam_e))
        _, cm, cmed, _, _ = sk.block_compare(U_s, lam_s, slice(0, 3),
                                             E, U_e, swb, match="fixed")
        return cm, cmed

    cm_w, _ = word2vec_dipole_mean()

    Pexp = np.outer(pfull, pfull) * (2 + Cth) / (2 - Cth)
    lam_counts = np.clip(Pexp * (2.0 * sk.WINDOW * Ntok), 1e-8, None)
    rng = np.random.default_rng(0)
    mults = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128]
    means, los, his = [], [], []
    print("POISSON SIMULATION under zonal truth "
          f"(dipole cos, {args.n_sims} draws, self-fit matched):")
    for mult in mults:
        ms = []
        for _ in range(args.n_sims):
            Ws = rng.poisson(lam_counts * mult).astype(float)
            Ws = np.triu(Ws, 1)
            Ws = Ws + Ws.T + sk.ALPHA
            P = Ws / (2.0 * sk.WINDOW * Ntok * mult)
            M = (P - np.outer(pfull, pfull)) \
                / (0.5 * (P + np.outer(pfull, pfull)))
            ms.append(dip_selffit(0.5 * (M + M.T))[0])
        means.append(np.mean(ms))
        los.append(np.percentile(ms, 5))
        his.append(np.percentile(ms, 95))
        print(f"    counts x{mult:>5}: mean cos {np.mean(ms):.2f}  "
              f"[5-95%: {np.percentile(ms, 5):.2f},"
              f"{np.percentile(ms, 95):.2f}]")
        if mult == 1:
            ms1 = np.asarray(ms)
    print(f"    OBSERVED (Word2Vec): {cm_w:.2f}")
    pct = 100.0 * float(np.mean(ms1 <= cm_w))
    print(f"    OBSERVED vs x1 sims: percentile {pct:.1f}% "
          f"({int(np.sum(ms1 <= cm_w))}/{len(ms1)} sims <= observed)")

    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.plot(mults, means, "o-", color="tab:blue",
            label="simulated: zonal truth + Poisson counts")
    ax.fill_between(mults, los, his, color="tab:blue", alpha=0.15,
                    label="5-95% of simulations")
    ax.scatter([1], [cm_w], marker="*", s=240, color="tab:orange",
               zorder=5, label=f"Word2Vec ({cm_w:.2f})")
    ax.axhline(0.93, color="tab:red", ls="--", lw=1.2)
    ax.text(0.02, 0.86,
            "Mistral Large 2\nper-object cosine\nsimilarity (0.93)",
            color="tab:red", fontsize=17, va="top", ha="left",
            linespacing=1.15, transform=ax.transAxes)
    ax.set_xscale("log")
    ax.set_xticks(mults)
    ax.set_xticklabels(["1/4", "1/2", "1", "2", "4", "8", "16", "32", "64", "128"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("pair-count multiplier (x book corpus)", fontsize=18)
    ax.set_ylabel("per-object cosine similarity", fontsize=18)
    ax.tick_params(axis="both", labelsize=16)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", fontsize=16)
    fig.tight_layout()
    out = Path(args.out)
    pdf = out if out.suffix.lower() == ".pdf" else out.with_suffix(".pdf")
    png = pdf.with_suffix(".png")
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print(f"saved -> {pdf} + {png}")


if __name__ == "__main__":
    main()
