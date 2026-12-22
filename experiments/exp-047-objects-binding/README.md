# exp-047: objects, attributes, relations and binding

**Status:** done 2026-12-16 · **Owner:** oddharak · **Outputs:** `/workspace/results/oddharak/exp-047-objects-binding/`, local copy in `results/exp-047-objects-binding/`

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

**Added 2026-12-16, after A to C and before any of its scores: the dataset's paraphrase P2** (Mistral-7B, corrected by two experts; about 5 words changed, N changes 1 to 3).

- Same scoring, layer pairs and clamp values as A, every item except the 6 whose N or P2 equals P1.
- **Tests (Holm, 5):** false caption minus paraphrase, score(N) - score(P2), in each of the five categories. DINOv2, k = 10, ten LLMs. Above 0: the true paraphrase aligns worse than the false caption.
- Also: loss of P2 against P1, the two swap sets pooled, baselines, other vision models, the older scoring (all captions replaced at once).

## Run

`prepare.py` locally, `run.py` through `infra/runpod/run_exp047.sh`, `analyze.py` and `plot.py` locally. Tests: `tests/test_exp047_objects_binding.py`.

## Results

Ten LLMs, DINOv2, mutual k-NN at k = 10. All numbers: `results/exp-047-objects-binding/tables.md`; figure: `figure.pdf` there. The original captions score .200 above chance (LLMs).

**Primary tests**

| test | loss difference / loss | p (Holm) | LLMs > 0 |
|---|---|---:|---:|
| object - attribute | +.060 [.042, .077] | .003 | 10/10 |
| object - relation | +.058 [.040, .076] | .003 | 10/10 |
| attributes swapped | +.006 [-.005, .017] | .45 | 9/10 |
| roles swapped | +.015 [-.016, .045] | .45 | 10/10 |

- **A wrong object costs .067 [.051, .082]. A wrong attribute costs .007 [-.003, .017], a wrong relation .009 [-.000, .018].** The gap holds for one-word edits, clean word classes, the same 353 images,
  deleted instead of replaced words, k = 100, the pair score and all five vision models (10/10 LLMs each time).
- **Another person's true caption costs nothing:** .000 [-.009, .009] over all 1,542 images, although it repeats only about 42% of the nouns.
- **The baselines show the same pattern.** Wrong object: word counts .041, word vectors .051, TF-IDF .096. In no category do LLMs lose reliably more than TF-IDF or weighted word vectors.
  Word counts treat every one-word edit alike, and still lose .033 for an object against .008 for an attribute.
- **Binding: no effect detected.** With exactly the same words: attributes .007 [-.004, .018], roles .007 [-.029, .042]. Role swaps have 222 images; an effect up to .045 is not excluded.
  The older scoring gives roles .037 [.006, .069], the only one of the swap checks whose interval excludes 0.
- **Five human captions (COCO-5k).** An image's LLM score varies as much over its five captions (SD .086) as between images (.080); the five set scores are .104 to .105.
  Within an image, each noun that another describer also uses adds .012 [.008, .016], an attribute .011 [.004, .017], a verb .010 [.004, .016], a preposition -.001 [-.006, .003].
  Captions hold 2.3 such nouns, 0.35 attributes and 0.48 verbs. So attributes that people agree on do help; they are rare. This is a correlation, not an intervention.
- **Word classes (COCO-5k).** Full caption .103, nouns alone .107, without nouns .023 (as many random words removed: .056). Adding attributes to the nouns: -.007 [-.011, -.003].
  Removing attributes: -.003 [-.006, -.000]; removing verbs and prepositions: -.011 [-.016, -.005]. TF-IDF and word vectors behave alike.

**Paraphrase P2 against false caption N, all items, ten LLMs** (`paraphrase.py`, `paraphrase.md`; above 0: the paraphrase aligns worse)

| category | N - P2 | p (Holm) | P1 - P2 |
|---|---|---:|---|
| object replaced | -.067 [-.087, -.048] | .004 | -.001 [-.014, .012] |
| attribute replaced | -.003 [-.023, .016] | .84 | .004 [-.014, .022] |
| relation replaced | -.011 [-.027, .006] | .58 | -.002 [-.017, .014] |
| attributes swapped | .008 [-.010, .026] | .84 | .014 [-.005, .033] |
| roles swapped | -.011 [-.042, .020] | .84 | .003 [-.026, .032] |

- **"A paraphrase costs more than a false caption" does not hold.** Both swap sets together: .004 [-.013, .020]. Over all items a paraphrase costs .004 [-.007, .015].
- The older scoring (all captions replaced at once) still shows it for attribute swaps, .033 [.008, .057], but not for role swaps, -.012 [-.045, .022].
- Word counts lose more under paraphrase than LLMs, by .016 [.003, .029]; TF-IDF loses nothing (-.003). Exploratory.
- P1 and N means reproduce the first run within .0004.
- **Why baselines differ** (`wording.py`, exploratory): word counts lose .022 [.015, .029] on the 44% of paraphrases that keep every content word, so the loss comes from the other words.
  TF-IDF loses nothing there (.002) nor where a noun is replaced (-.005 [-.015, .005]). Tolerating paraphrases is what meaning predicts, but down-weighting common words is enough.
- All captions replaced at once: paraphrases cost LLMs .016 to .037, baselines .009 to .029.

**Correction (2026-12-16).** "No loss" is too strong for attributes and relations: together they cost .009 [.002, .016], 10/10 LLMs (pooled after seeing the scores). Swaps together: .008 [-.004, .020], inconclusive.

**Reading.** Alignment follows first which objects a caption names; attributes and relations cost about an eighth as much. It does not show whether an LLM represents attributes or roles: the vision side or the measure may be blind to them.

**Limits.** SugarCrepe++ attribute and relation edits may be visually smaller than object edits. Intervals are wide by design (image error x 1.5, 4 degrees of freedom).

**Checks.** Caption 1 of COCO reproduces the stored scores of exp-036 within .0002 (Qwen2.5-1.5B, five vision models). Three RTX PRO 4500 pods, about 25 min each, about $1, terminated. Paraphrases: one more pod, about 25 min, $0.30, terminated.
