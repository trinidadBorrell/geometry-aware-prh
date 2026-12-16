# exp-047: objects, attributes, relations and binding

**Status:** approved and started 2026-12-16 · **Owner:** oddharak · **Outputs:** `/workspace/results/oddharak/exp-047-objects-binding/`, local copy in `results/exp-047-objects-binding/`

## Question

Does LLM-vision alignment follow which objects a caption names, with attributes, relations and who-has-what adding little?

- **Content** (is the right one named?): SugarCrepe++ replace_obj (1,652 items), replace_att (788), replace_rel (1,406).
- **Binding** (is it attached to the right thing?): swap_att (666), swap_obj (245).

## Rules, written before the run (a five-LLM pilot, `pilot.py`, had been seen)

- **A. SugarCrepe++, every item.** A caption looks for its k nearest captions among the original captions of all 1,542 images, its own image left out. Score: share that are also the image's k nearest.
  Layer pair: best on the original captions, the same for every version. Loss = score(P1) - score(changed caption); items of an image are averaged first.
  Changed captions: false caption N; P1 without the edited words (D, replace sets); the four other people's captions (O).
- **Primary tests (Holm, 4):** object - attribute, object - relation (replace sets), attribute swap, role swap. DINOv2, k = 10, mean over ten LLMs.
  Interval: exp-045's, t(4) over image error (x 1.5) and LLM families. All items except the 2 whose N equals P1.
- **Checks of A:** swaps with exactly P1's words; one-word edits; edits that change only the expected word class; the images in all three replace sets; k = 100; the pair score; other vision models; the paper's older scoring.
- **B. Five captions per image (COCO-5k).** Spread of an image's score over its five captions. Within an image: does the caption that shares more nouns (attributes, verbs, prepositions) with the other four people's captions align better, at equal length?
- **C. Word classes (COCO-5k, caption 1).** Nouns kept, with attributes, with relation words; each class removed; two random controls each. Calibrated alignment, own best layers.
- Baselines in A to C: word counts, TF-IDF, five sets of word vectors, unweighted and weighted. Nothing fitted on the captions.
- A swap interval that includes 0 is "no effect detected", reported with its upper end.

## Run

`prepare.py` locally, `run.py` through `infra/runpod/run_exp047.sh`, `analyze.py` locally. Tests: `tests/test_exp047_objects_binding.py`.
