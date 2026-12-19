# exp-051: local geometry of caption edits (pilot A0, SugarCrepe++)

**Status:** code ready 2026-12-19, not run · **Owner:** oddharak · **Outputs:** `/workspace/results/oddharak/exp-051-edit-geometry/`, local copy in `results/exp-051-edit-geometry/`

## Question

For the same edits of the same caption, how do LLMs and word-level representations differ in the relative distance they give to each edit?
Plan: `../plan-edit-geometry-2026-12-19.md` (option A0). Idea from metric similarity analysis (Cayco-Gajic & Pellegrino, arXiv 2603.28764):
compare the local metric two representations induce on the same input directions, ignoring scale and rotation.

## Rules (written before any score; protocol, changelog of 2026-12-19)

- **Edits of P1 (each item's original caption):** false caption N, expert paraphrase P2, P1 without the edited words D (replace sets), the other four people's captions O1-O4. All 4,757 items.
- **Local metric:** displacements d_k = phi(edit_k) - phi(P1), G = D D^T. Features as exp-047. LLM layer: exp-047's best with DINOv2 (k = 10); embedding layer and all layers as checks.
- **R1:** log2 distance ratios NP (N / P2), NO (N / O, O = root mean square of the four), PO, DN; profiles; absolute distances.
- **Primary tests (Holm, 6):** NP of the LLMs minus counts and minus `tfidf_wt`, three replace categories. Guess: LLMs above counts in all three; no direction predicted against TF-IDF.
- **Swap sets:** word-level distance of N is 0, so NP is reported for LLMs alone.
- **R2:** spectral ratio d = 1 - sqrt(lambda_min / lambda_max) of G_A v = lambda G_B v per item; replace sets over all seven edits, swap sets over P2 and O1-O4. Descriptive.
- **Checks:** one-word edits, clean word class, LLM dimensions standardised before l2, all layers.
- **Reproduction:** the job stops unless DINOv2 overlaps from these features match exp-047's (0.001 word-level, 0.005 LLMs).

## Run

`run.py` through `infra/runpod/run_exp051.sh` (GPU pod; exp-047's `texts.json.gz` in `/root/up`), then `analyze.py` locally. Tests: `tests/test_exp051_edit_geometry.py`.
