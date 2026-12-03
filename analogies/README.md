# Analogies

Run everything from this directory after activating the repo environment
(see the top-level README). The eight words are king, queen, kings,
queens, man, woman, men, women, with attributes gender, plurality, and
royalty (\(G = \mathbb{Z}_2^3\)).

## Corpus

The counts are Matt Mahoney’s `fil9` (cleaned Wikipedia, about \(10^9\)
bytes). `text8`, used for months, is its first tenth. Build `fil9` from
`months/` with the filter already in that folder:

```bash
cd ../months
wget http://mattmahoney.net/dc/enwik9.zip
unzip enwik9.zip
perl wikifil.pl enwik9 > fil9.txt
```

The scripts below look for `../months/fil9.txt` and use a window of 10.

## Vectors

fastText crawl-300d-2M and GloVe 840B are read by `new_models.py`. On a
first run only the eight word rows are downloaded, into
`.analogy_vec_cache/`. Qwen2.5-1.5B layer-19 states are cached in
`cube_mstar_cache/` after the first Qwen run.

## Figures

```bash
python3 cube3_fasttext_main.py --text ../months/fil9.txt --window 10 \
    --model Qwen/Qwen2.5-1.5B --layer 19
python3 appendix_flip_four.py --text ../months/fil9.txt --window 10 \
    --model Qwen/Qwen2.5-1.5B --layer 19
```

- `cube3_fasttext_main.py` — Figure 2 and Figure 7. Writes
  `cube3_fasttext_qwen.pdf`/`.png` and
  `walsh_spectral_fasttext_qwen.pdf`/`.png`. Prints the corpus
  invariance \(R^2\) and the seven cosine similarities for the spectral,
  fastText, GloVe, and Qwen panels.
- `appendix_flip_four.py` — Figure 8, the product
  \((W_{\mathrm{kings}} - W_{\mathrm{king}})(W_{\mathrm{men}} - W_{\mathrm{man}})\)
  for those four sources. Writes
  `appendix_cube_fil9_king_kings_four.pdf`/`.png`.

## Numbers

```bash
python3 appendix_cube_figures.py --text ../months/fil9.txt --window 10
python3 appendix_g_nulls.py --text ../months/fil9.txt --window 10 \
    --model Qwen/Qwen2.5-1.5B --layer 19
python3 llm_cube_mode.py --model Qwen/Qwen2.5-1.5B \
    --source layer --select-layer
```

- `appendix_cube_figures.py` — prints the \(\mathbb{Z}_2^3\) \(R^2\) and
  the independent-attribute \(R^2\) (singletons only), and their
  difference. It also writes `appendix_cube_projections`,
  `appendix_cube_analogies`, `appendix_cube_king_kings`, and
  `appendix_cube_metrics.json`. The four-source flip plot in the paper
  is `appendix_flip_four.py`.
- `appendix_g_nulls.py` — the Appendix G nulls for Figures 2 B and 7:
  a random direction in \(\mathbb{R}^7\), a random orthonormal basis,
  all \(8!\) word permutations, and a random frame in the complement of
  the first three columns. Prints only. `--n` defaults to 50,000.
- `llm_cube_mode.py` — leave-two-out linear probe of the three
  attributes. Layer 19 is the layer with the highest held-out \(R^2\).
  `--select-layer` also writes `llm_cube_modes_layer_probe.pdf`/`.png`,
  then a cube figure `llm_cube_modes.pdf`/`.png`. The figure scripts
  take `--layer 19` and do not repeat the sweep.

`cube3_corpus_llm.py`, `cube_case.py`, `mine_cube_trichotomy.py`, and
`new_models.py` are imported by the scripts above (co-occurrence counts,
the Walsh match, and the pretrained vectors). `llm_cube_mode.py` is also
the loader for the Qwen hidden states.
