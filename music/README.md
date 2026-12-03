# Music


## Get the chords

We must first assemble our corpus. Before running any other script `extract_chords.py` pulls the Bach chorales from music21. 
Each score is chordified.  Downstream scripts
default to the **full** vocabulary, namely activate the environment repo and run

```bash
python3 extract_chords.py --vocab full
```

This writes `chord_sequences_full.json`, where the corpus considers all chords, not just the triads. Using `--vocab triads` instead
forms `chord_sequences.json` which only contains the 24 triads.

## Bach analyses

These read `chord_sequences_full.json` by default (override with `--sequences`):

```bash
python3 window_sweep.py
python3 symmetry_model_comparison.py
```

- `window_sweep.py` — rotation angles, irrep purities, and
  eigenvalues vs co-occurrence window. Writes `window_sweep.pdf`/`.png`.
  For window 3 it also writes `bach_plane_irreps.pdf`/`.png` and prints
  each plane's isotypic energy.
- `symmetry_model_comparison.py` — homogeneity \(R^2\) of candidate
  symmetries on the full \(M^*\), and held-out cosine on random halves
  of the chorales. Writes `model_comparison.pdf`/`.png` and
  `model_comparison_metrics.json`.

`chordlib.py` and `triad_colors.py` are shared (tokens, \(M^*\), labels,
irreps, colors). Do not run them directly. `heatmap_theory.py` supplies
the shared drawing; running it writes `heatmap_theory.pdf`/`.png`, which
is not a paper figure.

## ChordBERT

First cache layer-wise Grams (Hugging Face
`StravynDynamics/ChordBert`; need to run `extract_chords.py` first)
by running:

```bash
python3 chordbert_dihedral.py
```

This writes `chordbert_grams.npz` and the isotypic-purity heatmap
`chordbert_e5_purity.pdf`/`.png`. The paper figures that use those Grams
are:

```bash
python3 heatmap_wordvec_main.py
python3 heatmap_chordbert.py
```

- `heatmap_wordvec_main.py` — the cyclic four-panel figure and the
  circle-of-fifths row (spectral, Word2Vec, GloVe, ChordBERT). Writes
  `heatmap_chordbert_word2vec.pdf`/`.png` and
  `fifths_bach_word2vec_glove.pdf`/`.png`. Prints the \(D_{12}\) \(R^2\),
  the chord cosines, the leading-plane isotypic energy, the GloVe plot
  scale, and a 500-shuffle chord-label null for Word2Vec and GloVe.
  Word2Vec and GloVe are cached in `wordvec_cache/`.
- `heatmap_chordbert.py` — ChordBERT layer-3 irrep bars and the same
  four-panel layout with a Bach eigenplane instead of Word2Vec. Writes
  `fig_chordbert_l3_irreps.pdf`/`.png` and
  `heatmap_chordbert.pdf`/`.png`. Prints the chord-permutation null
  (`--null_rounds` defaults to 2000), including how many shuffles reach
  the observed \(D_{12}\) \(R^2\). Uses
  `label_positions_heatmap_chordbert.json` unless you pass `--place`.

`heatmap_wordvecs.py` trains the cached embeddings and is imported by
`heatmap_wordvec_main.py`. Running it on its own writes
`wordvec_planes.pdf`/`.png`.
