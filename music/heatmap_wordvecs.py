"""
heatmap_wordvecs.py
-------------------
Bach PC1–PC2 theory overlay, but the filled (empirical) points come from
Word2Vec and GloVe trained from scratch on the Bach chorale sequences
(not pretrained Google News / Wikipedia vectors).

Theory (open circles) is unchanged: the leading D12 irrep mode of Bach
M*, same as the Bach panel in heatmap_chordbert.py / heatmap_theory.py.
Empirical (filled) is the leading 2D plane of the 24 triad vectors
(top-2 eigenplane of the centered Gram). Orthogonal Procrustes aligns
theory onto that plane. An isotropic plot scale is applied to GloVe
only; Word2Vec is rotation only (theory already carries sqrt(lam)).

Also prints the appendix diagnostic: first 6 empirical dimensions vs the
top-3 D12 theory modes, one orthogonal Procrustes per 2D plane, for each
of Word2Vec and GloVe (mean / median cosine overall and per plane).

Training (same --sequences / --window as M*):
  * Word2Vec: skip-gram + negative sampling in PyTorch.
  * GloVe: weighted log-co-occurrence factorization of chordlib's
    windowed count matrix (AdaGrad, Pennington et al.).
  Vectors are cached in wordvec_cache/ (keyed by corpus / dim / window /
  seed / epochs). Later runs load them; pass --refresh-cache to retrain.

Writes one two-panel figure (Word2Vec left, GloVe right):
  wordvec_planes.pdf/.png
  Majors/minors use the cyclic red/blue shade wheels in triad_colors.py
  (same as heatmap_chordbert_cyclic.py).

Label placement:
  --place  Open the actual two-panel figure (legend included). Drag
           labels, close the window to write
           label_positions_wordvec_planes.json and export that same
           figure. This is the default. Headless: --no-place.

Usage:  python3 heatmap_wordvecs.py
            [--sequences chord_sequences_full.json] [--window 3]
            [--dim 50] [--epochs 100] [--glove-max-iter 2000]
            [--seed 0] [--out wordvec_planes]
            [--place | --no-place]
            [--positions label_positions_wordvec_planes.json]
            [--refresh-cache]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import chordlib as cl
import heatmap_theory as fht
import triad_colors as tc

DEFAULT_POS = "label_positions_wordvec_planes.json"
_CACHE = Path(__file__).resolve().parent / "wordvec_cache"
_FIGSIZE = (12.4, 6.8)


def _cache_paths(seq_path, window, dim, seed, epochs, glove_max_iter):
    _CACHE.mkdir(exist_ok=True)
    stem = Path(seq_path).stem
    tag = f"{stem}_d{dim}_w{window}_s{seed}"
    return dict(
        w2v=_CACHE / f"w2v_{tag}_e{epochs}.npy",
        glove=_CACHE / f"glove_{tag}_m{glove_max_iter}.npy",
    )


def _load_or_train(path, train_fn, refresh, name):
    if path.is_file() and not refresh:
        X = np.load(path)
        print(f"loaded {name} {path.name}  shape {X.shape}")
        return X
    X = train_fn()
    np.save(path, X)
    print(f"cached {name} -> {path.name}  shape {X.shape}")
    return X


def chord_cosines(E, T):
    cos = [E[i] @ T[i] /
           max(np.linalg.norm(E[i]) * np.linalg.norm(T[i]), 1e-12)
           for i in range(cl.N)]
    return float(np.mean(cos)), float(np.median(cos)), float(np.min(cos))


def train_word2vec(seqs, window, dim, epochs, seed, n_neg=5, lr=0.01):
    import torch
    import torch.nn.functional as F

    sents = [np.asarray(s, dtype=np.int64) for s in seqs if len(s) > 1]
    V = int(max(s.max() for s in sents)) + 1
    left, right = [], []
    for ids in sents:
        for d in range(1, window + 1):
            a, b = ids[:-d], ids[d:]
            m = a != b
            left.append(a[m])
            right.append(b[m])
            left.append(b[m])
            right.append(a[m])
    ctr = np.concatenate(left)
    ctx = np.concatenate(right)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    print(f"Word2Vec skip-gram (torch {device}): {len(sents)} sequences, "
          f"{len(ctr)} pairs, dim {dim}, window {window}, {epochs} epochs, "
          f"seed {seed}")
    counts = np.bincount(np.concatenate(sents), minlength=V).astype(np.float64)
    noise = np.power(np.maximum(counts, 1.0), 0.75)
    noise /= noise.sum()
    noise_t = torch.tensor(noise, device=device, dtype=torch.float32)
    in_emb = torch.nn.Embedding(V, dim).to(device)
    out_emb = torch.nn.Embedding(V, dim).to(device)
    scale = 0.5 / dim
    torch.nn.init.uniform_(in_emb.weight, -scale, scale)
    torch.nn.init.uniform_(out_emb.weight, -scale, scale)
    opt = torch.optim.Adam(
        list(in_emb.parameters()) + list(out_emb.parameters()), lr=lr)
    ctr_t = torch.tensor(ctr, device=device, dtype=torch.long)
    ctx_t = torch.tensor(ctx, device=device, dtype=torch.long)
    n, batch = ctr_t.shape[0], min(65536, ctr_t.shape[0])
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch):
            ix = perm[start:start + batch]
            c, o = ctr_t[ix], ctx_t[ix]
            B = c.shape[0]
            v_c = in_emb(c)
            pos = (v_c * out_emb(o)).sum(1)
            neg = torch.multinomial(noise_t, B * n_neg, replacement=True)
            v_n = out_emb(neg.view(B, n_neg))
            neg_s = (v_c.unsqueeze(1) * v_n).sum(2)
            loss = (-F.logsigmoid(pos).mean()
                    - F.logsigmoid(-neg_s).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    X = in_emb.weight.detach().float().cpu().numpy()
    missing = [i for i in range(cl.N) if counts[i] == 0]
    if missing:
        raise SystemExit(f"Word2Vec missing triads {missing}")
    return X[:cl.N]


def train_glove(seqs, window, dim, seed, xmax=100.0, alpha=0.75, lr=0.05,
                max_iter=2000, tol=1e-3, patience=5):
    """GloVe on the same symmetric windowed counts used for M*.

    AdaGrad until relative SSE drop < tol for `patience` steps (same
    plateau rule as cube_wordvecs), capped at max_iter.
    """
    V = max(max(s) for s in seqs) + 1
    C = cl.cooccurrence_counts(seqs, V, window)
    ii, jj = np.where(C > 0)
    x = C[ii, jj]
    f = np.minimum(1.0, (x / xmax) ** alpha)
    logx = np.log(x)
    rng = np.random.default_rng(seed)
    scale = 0.5 / dim
    W = rng.normal(0.0, scale, (V, dim))
    Wt = rng.normal(0.0, scale, (V, dim))
    b = np.zeros(V)
    bt = np.zeros(V)
    gW = np.ones_like(W)
    gWt = np.ones_like(Wt)
    gb = np.ones(V)
    gbt = np.ones(V)
    print(f"GloVe: {V} tokens, {len(x)} nonzero pairs, dim {dim}, "
          f"max_iter {max_iter}, tol {tol:g}, seed {seed}")
    sse_prev = None
    flat = 0
    last_it = 0
    for it in range(max_iter):
        pred = np.sum(W[ii] * Wt[jj], 1) + b[ii] + bt[jj]
        diff = pred - logx
        sse = float(np.sum(f * diff ** 2))
        rel = (abs(sse_prev - sse) / max(sse_prev, 1e-12)
               if sse_prev is not None else 1.0)
        last_it = it + 1
        if last_it <= 5 or last_it % 50 == 0:
            print(f"  iter {last_it}/{max_iter}  weighted SSE {sse:.4g}  "
                  f"rel {rel:.3g}")
        coef = 2.0 * f * diff
        dW = np.zeros_like(W)
        dWt = np.zeros_like(Wt)
        db = np.zeros(V)
        dbt = np.zeros(V)
        np.add.at(dW, ii, coef[:, None] * Wt[jj])
        np.add.at(dWt, jj, coef[:, None] * W[ii])
        np.add.at(db, ii, coef)
        np.add.at(dbt, jj, coef)
        gW += dW ** 2
        gWt += dWt ** 2
        gb += db ** 2
        gbt += dbt ** 2
        W -= lr * dW / np.sqrt(gW)
        Wt -= lr * dWt / np.sqrt(gWt)
        b -= lr * db / np.sqrt(gb)
        bt -= lr * dbt / np.sqrt(gbt)
        sse_prev = sse
        if rel < tol:
            flat += 1
            if flat >= patience:
                print(f"  GloVe converged at iter {last_it}  "
                      f"(rel SSE drop < {tol:g} for {patience} steps); "
                      f"SSE {sse:.4g}")
                break
        else:
            flat = 0
    else:
        print(f"  GloVe hit max_iter={max_iter}  (last rel {rel:.3g}); "
              f"SSE {sse:.4g}")
    X = W[:cl.N] + Wt[:cl.N]
    missing = [i for i in range(cl.N) if C[i].sum() == 0]
    if missing:
        raise SystemExit(f"GloVe missing triads {missing}")
    return X


def bach_theory_plane(M):
    """Leading D12 theory mode, scaled by sqrt(lam); same as Bach panel."""
    r, lam, V = cl.theory_modes(M)[0]
    Th = np.column_stack([np.sqrt(max(lam, 0)) * V[:, a]
                          for a in range(V.shape[1])])
    return r, lam, Th


def align_theory(Emp, Th, scale_plot=True):
    """Orthogonal Procrustes. Theory predicts scale 1 (both sides are
    V sqrt(lam)); an extra isotropic s is only for the figure."""
    R, rel = cl.procrustes(Emp, Th)
    ThR = Th @ R
    s = float(np.sum(Emp * ThR) / max(np.sum(ThR * ThR), 1e-12))
    if scale_plot:
        ThR = ThR * s
    return ThR, s, rel


def gram_coords(X, k):
    Xc = X - X.mean(0, keepdims=True)
    G = Xc @ Xc.T
    lam_e, V_e = cl.embedding_modes(G, k=k)
    Emp = V_e * np.sqrt(np.clip(lam_e, 0, None))
    return Emp, lam_e, V_e


def report_per_plane(name, X, M, k_planes=3):
    """Appendix diagnostic: top-2k empirical coords vs top-k theory modes,
    one orthogonal Procrustes per 2D plane (same as heatmap_chordbert)."""
    k = 2 * k_planes
    Emp, lam_e, V_e = gram_coords(X, k)
    modes = cl.theory_modes(M)[:k_planes]
    if len(modes) < k_planes:
        raise SystemExit(
            f"only {len(modes)} theory modes available; need {k_planes}")
    cols, names, lams = [], [], []
    for r, lam, V in modes:
        if V.shape[1] != 2:
            raise SystemExit(
                f"theory mode [{r}] has width {V.shape[1]}, expected 2 "
                f"for plane-wise Procrustes")
        for a in range(V.shape[1]):
            cols.append(np.sqrt(max(lam, 0)) * V[:, a])
        names.append(r)
        lams.append(lam)
    Th = np.column_stack(cols)

    Th_aligned = np.zeros_like(Th)
    print(f"\n{name} top-{k} embeddings: per-plane Procrustes "
          f"(no global {k}D orthogonal):")
    print(f"  empirical eigenvalues: {np.round(lam_e, 4)}")
    print(f"  theory modes: " +
          ", ".join(f"{names[p]}({lams[p]:+.2f})" for p in range(k_planes)))
    plane_means = []
    for p in range(k_planes):
        sl = slice(2 * p, 2 * p + 2)
        Ep, Tp = Emp[:, sl], Th[:, sl]
        Rp, _ = cl.procrustes(Ep, Tp)
        Tp_a = Tp @ Rp
        Th_aligned[:, sl] = Tp_a
        mean, med, mn = chord_cosines(Ep, Tp_a)
        ov = cl.subspace_overlap(V_e[:, sl], modes[p][2])
        plane_means.append(mean)
        print(f"  plane {p + 1} [{names[p]}]  PC{2 * p + 1}-{2 * p + 2}: "
              f"mean cos {mean:.3f}, median {med:.3f}, min {mn:.3f}, "
              f"overlap {ov:.3f}")

    mean, med, mn = chord_cosines(Emp, Th_aligned)
    print(f"  full {k}D after plane-wise R's: "
          f"mean cos {mean:.3f}, median {med:.3f}, min {mn:.3f}")
    print(f"  {name} appendix line: {mean:.2f} (median {med:.2f}) overall; "
          f"planes " + ", ".join(f"{m:.2f}" for m in plane_means))
    return Emp[:, :2], Th_aligned[:, :2]


def fit_plane(name, X, M, scale_plot=True):
    print(f"\n=== {name} ===")
    Emp, lam_e, _ = gram_coords(X, 2)
    r, lam, Th = bach_theory_plane(M)
    Th, s, rel = align_theory(Emp, Th, scale_plot=scale_plot)
    mean, med, mn = chord_cosines(Emp, Th)
    print(f"theory mode [{r}] lam {lam:+.2f}; plot scale {s:.4g} "
          f"(cosine is scale-invariant); rel residual {rel:.3f}")
    print(f"empirical Gram eigs: {np.round(lam_e, 4)}")
    print(f"chord cos: mean {mean:.3f}, median {med:.3f}, min {mn:.3f}")
    pur = cl.plane_purity(Emp)
    best = max(pur, key=pur.get)
    print(f"leading-plane isotypic energy: {best} {pur[best]:.3f}")
    return Emp, Th


def cosine_permutation_null(X, Th, n=500, seed=0):
    """Shuffle the 24 chord labels, refit the leading plane, and
    Procrustes it onto the fixed theory plane.

    Returns the null mean cosine and the upper end of its 95%
    interval (the 97.5 percentile), the same summary as the
    chord-label null in heatmap_chordbert.py.
    """
    rng = np.random.default_rng(seed)
    scores = np.empty(n)
    for t in range(n):
        emp, _, _ = gram_coords(X[rng.permutation(len(X))], 2)
        R, _ = cl.procrustes(emp, Th)
        scores[t], _, _ = chord_cosines(emp, Th @ R)
    return float(scores.mean()), float(np.quantile(scores, 0.975))


def _use_place_backend():
    """Pick a GUI matplotlib backend so plt.show() blocks for drag-editing."""
    import matplotlib
    for backend in ("TkAgg", "QtAgg", "Qt5Agg", "GTK3Agg"):
        try:
            matplotlib.use(backend, force=True)
            break
        except Exception:
            continue
    else:
        raise SystemExit(
            "--place needs a GUI matplotlib backend (TkAgg/QtAgg); "
            "none could be loaded (pass --no-place for a headless export)")
    print(f"interactive backend: {matplotlib.get_backend()}")
    if matplotlib.get_backend().lower() == "agg":
        raise SystemExit(
            "still on non-interactive Agg; cannot open label editor "
            "(pass --no-place for a headless export)")


def _panel_saved_usable(saved, panel, E):
    """True if this panel has sidecar keys that are not all sitting on dots."""
    n_keys = 0
    n_on = 0
    for i in range(cl.N):
        key = f"{panel}:{i}"
        if key not in saved:
            continue
        n_keys += 1
        dx = saved[key][0] - float(E[i, 0])
        dy = saved[key][1] - float(E[i, 1])
        if dx * dx + dy * dy < 1e-6:
            n_on += 1
    return n_keys > 0 and n_on < n_keys


def _apply_panel_positions(texts, saved, panel):
    n = 0
    for i, t in enumerate(texts):
        key = f"{panel}:{i}"
        if key in saved:
            xy = saved[key]
            t.set_position((float(xy[0]), float(xy[1])))
            n += 1
    return n


def _seed_place_editor(packs, pos_path, adjust_text):
    """Reuse saved placements per panel; otherwise seed with adjustText."""
    saved = json.load(open(pos_path)) if os.path.exists(pos_path) else {}
    names = ("Word2Vec", "GloVe")
    for p, (texts, E) in enumerate(packs):
        if _panel_saved_usable(saved, p, E):
            n = _apply_panel_positions(texts, saved, p)
            print(f"{names[p]}: loaded {n} saved labels from {pos_path}")
            continue
        if any(f"{p}:{i}" in saved for i in range(cl.N)):
            print(f"{names[p]}: saved labels were on-dot / incomplete; "
                  f"seeding with adjustText")
        adjust_text(
            texts, x=E[:, 0], y=E[:, 1], ax=texts[0].axes,
            force_text=(0.5, 0.5), force_static=(0.2, 0.2),
            force_explode=(0.0, 0.0), expand=(1.2, 1.2),
            ensure_inside_axes=True,
        )


def draw_two_panel(Emp_w, Th_w, Emp_g, Th_g, plt):
    """The exported Word2Vec | GloVe figure, including the legend.

    The place editor is this same figure so dragged labels land where
    they were put. Extra bottom room keeps the legend on-canvas in the
    GUI (savefig still crops with bbox_inches='tight').
    """
    fig, axes = plt.subplots(1, 2, figsize=_FIGSIZE)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.18,
                        wspace=0.22)
    packs = [
        fht.theory_panel(axes[0], Emp_w, Th_w, 0),
        fht.theory_panel(axes[1], Emp_g, Th_g, 0),
    ]
    axes[0].set_title("Word2Vec", fontsize=20, pad=12)
    axes[1].set_title("GloVe", fontsize=20, pad=12)
    for texts, _ in packs:
        tc.color_overlay(texts[0].axes, texts)
    fig.canvas.draw()
    b0, b1 = axes[0].get_position(), axes[1].get_position()
    fig.legend(handles=tc.legend_handles(), fontsize=16,
               bbox_to_anchor=(0.5 * (b0.x0 + b1.x1), b0.y0 - 0.04),
               **tc.legend_kwargs())
    fig.canvas.draw()
    return fig, packs


def save_two_panel(Emp_w, Th_w, Emp_g, Th_g, out_stem, adjust_text, plt,
                   pos_path=None, place=False):
    import matplotlib

    fig, packs = draw_two_panel(Emp_w, Th_w, Emp_g, Th_g, plt)
    if place:
        _seed_place_editor(packs, pos_path, adjust_text)
        if not matplotlib.is_interactive() and \
                matplotlib.get_backend().lower() == "agg":
            raise SystemExit(
                f"backend {matplotlib.get_backend()!r} is non-interactive; "
                f"re-run with a GUI display (TkAgg/QtAgg) or pass --no-place")
        drag_handles = [fht.DragText(t) for texts, _ in packs for t in texts]
        fht.size_place_window(fig)
        print("Drag labels on this figure (legend included), then close -> "
              f"{pos_path}")
        print(f"(backend={matplotlib.get_backend()})")
        plt.show(block=True)
        fht.dump_positions(packs, pos_path, fig=fig)
        del drag_handles
        plt.close(fig)
        fig, packs = draw_two_panel(Emp_w, Th_w, Emp_g, Th_g, plt)
        fht.apply_saved_positions(packs, pos_path)
    elif pos_path and os.path.exists(pos_path):
        fht.apply_saved_positions(packs, pos_path)
    else:
        for texts, E in packs:
            adjust_text(
                texts, x=E[:, 0], y=E[:, 1], ax=texts[0].axes,
                force_text=(0.5, 0.5), force_static=(0.2, 0.2),
                force_explode=(0.0, 0.0), expand=(1.2, 1.2),
                ensure_inside_axes=True,
            )
    pdf = out_stem if out_stem.lower().endswith(".pdf") else out_stem + ".pdf"
    png = pdf[:-4] + ".png"
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"saved -> {pdf}")
    print(f"saved -> {png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", default="chord_sequences_full.json")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--dim", type=int, default=50,
                    help="Word2Vec / GloVe embedding dimension")
    ap.add_argument("--epochs", type=int, default=100,
                    help="Word2Vec skip-gram epochs")
    ap.add_argument("--glove-max-iter", type=int, default=2000,
                    help="GloVe AdaGrad cap; stops early on SSE plateau")
    ap.add_argument("--glove-tol", type=float, default=1e-3)
    ap.add_argument("--glove-patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k-planes", type=int, default=3,
                    help="theory / empirical planes for the cosine report "
                         "(default 3 = first 6 dimensions)")
    ap.add_argument("--out", default="wordvec_planes")
    ap.add_argument("--place", dest="place", action="store_true",
                    help="interactive drag-to-place labels; write JSON on close "
                         "(default)")
    ap.add_argument("--no-place", dest="place", action="store_false",
                    help="headless export; reuse saved label JSON if present")
    ap.add_argument("--positions", default=None,
                    help="JSON sidecar for labels "
                         f"(default: {DEFAULT_POS})")
    ap.add_argument("--refresh-cache", action="store_true",
                    help="retrain Word2Vec / GloVe even if wordvec_cache/ "
                         "already has vectors")
    ap.set_defaults(place=True)
    args = ap.parse_args()

    import matplotlib
    if args.place:
        _use_place_backend()
    else:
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
    M = cl.triad_block(*cl.mstar(seqs, window=args.window))
    print(f"sequences: {args.sequences}  ({len(seqs)} pieces)  "
          f"D12 R^2: {cl.r2(M, cl.d12_labels()):.3f}")

    need = 2 * args.k_planes
    if args.dim < need:
        print(f"warning: --dim {args.dim} < {need}; higher planes of the "
              f"24x24 Gram will be weak")

    paths = _cache_paths(args.sequences, args.window, args.dim, args.seed,
                         args.epochs, args.glove_max_iter)
    X_w = _load_or_train(
        paths["w2v"],
        lambda: train_word2vec(seqs, args.window, args.dim, args.epochs,
                               args.seed),
        args.refresh_cache, "Word2Vec")
    X_g = _load_or_train(
        paths["glove"],
        lambda: train_glove(seqs, args.window, args.dim, args.seed,
                            max_iter=args.glove_max_iter, tol=args.glove_tol,
                            patience=args.glove_patience),
        args.refresh_cache, "GloVe")
    Emp_w, Th_w = fit_plane("Word2Vec", X_w, M, scale_plot=False)
    Emp_g, Th_g = fit_plane("GloVe", X_g, M, scale_plot=True)
    report_per_plane("Word2Vec", X_w, M, k_planes=args.k_planes)
    report_per_plane("GloVe", X_g, M, k_planes=args.k_planes)
    pos_path = args.positions or DEFAULT_POS
    print(f"label positions file: {pos_path}")
    save_two_panel(Emp_w, Th_w, Emp_g, Th_g, args.out, adjust_text, plt,
                   pos_path=pos_path, place=args.place)


if __name__ == "__main__":
    main()
