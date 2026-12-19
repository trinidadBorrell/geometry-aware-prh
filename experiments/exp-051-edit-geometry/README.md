# exp-051: local geometry of caption edits (pilot A0, SugarCrepe++)

**Status:** done 2026-12-19 (pod kxmx2h6wzkm45z, RTX PRO 4500, about 30 min, about $0.35, terminated) · **Owner:** oddharak · **Outputs:** `/workspace/results/oddharak/exp-051-edit-geometry/`, local copy in `results/exp-051-edit-geometry/`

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

The first launch stopped when the container disk filled: the loader caches weights under `HF_HOME` itself, and the cleanup missed that folder (fixed in 7ac5c90).
The relaunch skipped the representations already saved. Reproduction: word-level within .00002 of exp-047's mean overlaps, LLMs within .00043.

## Results

All numbers: `results/exp-051-edit-geometry/analysis/analysis.md`; figures `depth.png`, `mds.png` there. Ratios are log2 distance ratios (-1: half as far).

**Primary: the guess was wrong in direction.** Relative to the paraphrase, LLMs put the false caption *closer* than every word-level representation does.

| category | NP LLMs | counts | TF-IDF | weighted vectors (median) | LLMs - counts (Holm p) | LLMs - TF-IDF (Holm p) |
|---|---|---:|---:|---:|---|---|
| object replaced | -0.50 [-0.61, -0.39] | -0.33 | +0.33 | +0.39 | -0.17 [-0.29, -0.06] (.013) | -0.84 [-0.98, -0.69] (<.001) |
| attribute replaced | -0.93 [-1.09, -0.78] | -0.41 | +0.12 | -0.08 | -0.53 [-0.67, -0.39] (.001) | -1.06 [-1.24, -0.87] (.001) |
| relation replaced | -0.53 [-0.61, -0.45] | -0.19 | -0.04 | -0.11 | -0.34 [-0.43, -0.26] (.001) | -0.50 [-0.63, -0.37] (.001) |

- **A true paraphrase is far for LLMs.** With a wrong object, the false caption lies at 0.71 times the paraphrase's distance; for TF-IDF and weighted word vectors the paraphrase is the closer one.
  The paraphrase lies at 0.74 times the distance of another person's caption of the image (PO -0.44); word-level: 0.38 to 0.60 (PO -0.73 to -1.41).
  The false caption against the other people's captions (NO) is about the same in both (-0.94 LLMs, -0.71 to -1.05 word-level, objects).
- **Deleting a word moves LLMs more than replacing it** (DN +0.26 objects, +0.08 attributes, +0.06 relations); for every word-level representation the replacement moves more (counts -0.45, weighted vectors -0.12).
- **Checks hold:** one-word edits, clean word class, standardised dimensions (all 18 contrasts negative, every interval excluding 0).
  Embedding layer: LLMs already below TF-IDF (-0.25 to -0.55); against counts +0.11 [-0.01, +0.23], +0.04 [-0.08, +0.16], -0.10 [-0.15, -0.05].
- **Depth:** NP falls from -0.19 (embedding) to -0.61 at a fifth of the depth and stays (objects); PO rises from -0.78 to -0.45 in the same span.
  Role swaps go the other way: NP -0.73 at the embedding layer, -0.24 at the last, so deeper layers separate a role swap more, relative to the paraphrase.
- **Length is not the cause** (exploratory, after the scores): where P2 and N keep P1's word count (438 items), NP is -0.64 for LLMs, +0.14 TF-IDF, +0.17 weighted fastText, -0.36 counts.
  Spearman of LLM distance of P2 with the change in word count: .09.

**R2 (spectral ratio, replace sets, seven edits).** LLMs share one local geometry: d .30 within families, .40 across. Against word-level representations d is .67 to .81,
more than word-level representations differ among themselves (.53 to .57) and more than an LLM differs from its own embedding layer (.66). The edits the LLMs stretch most relative
to word-level ones load on D and P2, the ones they shrink on N. Swap sets (P2 and O only): .52 to .74 against word-level, .24 to .33 among LLMs.

## Reading

At the layer that aligns best with vision, LLM geometry around a caption weighs *how a caption is said* (wording, structure, which words are present) heavily against *what it says*:
a meaning-preserving rewrite costs about as much as a different description of the scene, and more than a wrong object. Word-level representations weighted by rarity do the
opposite; counts sit between. This geometry differs from every word-level one by more than the word-level ones differ from each other, and it is shared across LLM families.
The difference is not about scale (R1 and R2 are scale-free) and not about length. What it does to alignment is open: exp-047 found that a paraphrase costs LLM alignment nothing,
so the LLM's large paraphrase distance stays within the caption's neighbourhood.

## Limits

- P2 changes about five words, N one to three; NP compares a larger edit with a smaller one, the same in all representations.
- One dataset; COCO-style captions; one best layer per LLM, picked with DINOv2.
- R2's loadings are means over items of squared eigenvector components, descriptive only.
