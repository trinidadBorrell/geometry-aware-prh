# exp-030: is the PRH capability trend lexical or compositional? (lexically deconfounded alignment)

**Status:** design, 2026-11-14 · **Owner:** oddharak · **Outputs:** `/workspace/results/oddharak/exp-030-deconfounded-trend/` (copy in local `results/exp-030-deconfounded-trend/`)

## Why the obvious test is circular

The planned test was: does the LLM capability trend (exp-023: mutual 10-NN vs 1 - bpb, Spearman 0.93) survive subtracting a static word-vector baseline?
- The general-text baseline does not depend on the LLM. Per ViT it is one constant.
- Subtracting a constant cannot change the ranking of 10 LLMs.
- exp-023's "trend survives the TF-IDF floor (0.93 to 0.92)" is the same near-tautology. Its floor varied only through the tokenizer.

A real test needs a baseline that differs between LLMs and holds each LLM's lexical knowledge fixed.

## Toy validation results (2026-11-14): regression deconfounding fails for kNN; conditional permutation works

Binding toy, `toy.py` and `toy_cpt.py`, n = 2000, 2 seeds.
- beta = image-relevant order information (colour-object binding).
- gamma = order information with no binding ("syntax").
- Values are calibrated score.

**At beta = 0 there is nothing to find, but every regression-type estimator reports alignment:**

| Estimator | mutual 10-NN | CKA |
|---|---:|---:|
| intact minus mean of 8 shuffles (no regression) | 0.055-0.059 | 0.12 |
| ridge residual on one shuffle (cross-fitted) | 0.04 | 0.01-0.07 |
| ridge residual on [shuffle mean, TF-IDF] | 0.06 | <= 0.01 |
| ridge residual on TF-IDF | 0.06-0.10 | 0.00-0.06 |

**Why:**
- A regression residual is uncorrelated with the baseline, but not independent of it.
- Captions with the same bag of words still get the same residual, so nearest neighbours still group them by content.
- CKA, global and linear, is deconfounded by linear residualisation. Mutual kNN, local, is not.
- The difference-of-shuffles estimator fails for a related reason: in a nonlinear network, any order change also changes how the lexical content is expressed.

**Conditional permutation test (Berrett et al., JRSS-B 2020)** instead breaks the image-caption pairing only among captions with the same bag of words. Whatever any order-free function of the words can explain stays in the null.

| | mutual 10-NN beyond bag | CKA beyond bag |
|---|---:|---:|
| beta = 0, gamma 0-2 | -0.0007 to +0.0003 (null sd 0.0004-0.002) | -0.0007 to 0.0000 |
| beta = 0.5 | +0.004 to +0.008 | +0.000 to +0.018 |
| beta = 1 | +0.007 to +0.043 | +0.001 to +0.061 |
| beta = 2 | +0.013 to +0.050 | +0.003 to +0.135 |
| TF-IDF baseline itself | 0.000 | 0.000 |

- It passes all pass rules: no false positives at any gamma, and it grows with beta.
- "Syntax" (gamma) dilutes the signal but never creates it.
- It works for any measure, and nothing is subtracted from a score. The readout is the observed score against a lexically conditioned null.

**Revised readout:** alignment beyond the bag of words = observed score minus the mean of the within-bag conditional null. This is LLM-specific, because the null is computed on each LLM's own features, so a capability trend in it is not circular.

**Open issue for real captions:** identical bags are rare (95% of toy items share a bag; real captions far fewer).
- Strata must be approximate: small clusters of lexically near-identical captions.
- Within-cluster lexical differences then count as "beyond words", so it errs towards finding alignment.
- Report it as a function of stratum resolution. The capability conclusion should hold as strata shrink.

## Question

Is the reason better LLMs align better with vision models in their **static lexical knowledge** (which words, and word similarity), or in **order-dependent composition**?

## Design

WIT-1024 (PRH's benchmark), the 10 PRH LLMs x 17 PRH ViTs, cached ViT features and intact-caption LLM features. Two new LLM inputs, extracted on one GPU pod:

| Code | LLM input | Keeps | Removes |
|---|---|---|---|
| I | intact caption (cached) | everything | nothing |
| S | caption tokens shuffled (seed 0; seed 1 as a check) | the LLM's knowledge of each token, plus context of a bag | order |
| W | each caption word passed alone (" " + word), hidden states averaged over the caption's words with TF-IDF weights | the LLM's static knowledge of each word | context and order |

Bommasani et al. (ACL 2020) distil static embeddings from contextual models the same way (decontextualised input). Their aggregated variant, which averages over a word's contexts in a corpus, is an option if W turns out too weak.

Readouts, per LLM, all layers, best ViT layer, Gröger's Algorithm 2 calibration (200 permutations):

1. **Plain alignment** of I, S and W.
   - Capability trend: Spearman with 1 - bpb over the 10 LLMs, per ViT, median over ViTs.
   - Within-family trends reported separately (BLOOMZ x5, OpenLLaMA x3, LLaMA x2), since families confound size.
2. **Deconfounded alignment** (`src/geoprh/deconfound.py`).
   - Residualise I on S, cross-fitted: fit a ridge map S -> I on 4 folds, take residuals on the 5th, then rotate. What remains is the part of the intact representation that the same LLM's order-free representation cannot predict.
   - Score these residuals against the ViT, with the permutation null on residuals.
   - Same with W in place of S, and with a TF-IDF / general-text static baseline (exp-029 wiki-10x vectors) as the LLM-independent reference.
3. **Capability trend of the deconfounded alignment:** the decisive readout.

Deconfounding is done on features, not by subtracting scores, so mutual kNN and CKA are never added or subtracted.

## Validation before the real data (toy, local)

A binding world. Each scene has two objects with a category and a colour, plus a background the caption never mentions.
- **"Vision":** a random network that sees which colour belongs to which object.
- **Captions:** name both objects and colours in order, so a bag of words loses the binding.
- **Text models:**
  - lexical-only: a random nonlinear function of the bag of words;
  - compositional: also sees the bound pairs;
  - their shuffled-input versions.

Pass rules, fixed now:
- deconfounded alignment of the lexical-only model on its shuffled version is within 2 null standard deviations of 0;
- the compositional model's deconfounded alignment is clearly above 0 and grows with the share of binding information;
- cross-fitted residuals do not create alignment under a shuffled pairing.

## Predictions and reading rules (fixed before running)

**Main readout:** median over ViTs of Spearman(deconfounded mutual 10-NN of I given S, 1 - bpb), and the same within BLOOMZ and within OpenLLaMA.

- **Compositional trend:**
  - the deconfounded trend stays strong (median Spearman >= 0.7, positive within BLOOMZ);
  - S and W show a weaker trend than I.
  - Reading: what improves with capability is how LLMs compose words in order.
- **Lexical trend:**
  - S (or W) shows the same trend as I (Spearman within 0.15);
  - the deconfounded trend is weak (median <= 0.3).
  - Reading: better LLMs align better because of better word knowledge, which the static baseline experiment could not see.
- **Mixed:** report both, and say which baseline (S or W) carries the trend.

Expectation (not a prediction): exp-022 / exp-026 found that the fine-scale gain above the lexical baseline needs order. So the compositional outcome is more likely for mutual 10-NN, and the lexical outcome for CKA.

## Cost

- **GPU extraction:** 10 LLMs (up to 13B, bf16) x 1024 shuffled captions x 2 seeds, plus about 5k isolated words, all hidden states.
  - One RTX PRO 4500 (32 GB) or similar.
  - Model downloads dominate.
  - About 1.5-2 h, about $1.5 at $0.72/h.
- **CPU scoring and calibration:** about 170 pairs x 3 inputs, plus deconfounding. A few hours on a 16-vCPU pod, about $2. It can run on the same pod after extraction.
