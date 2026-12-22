# Plan: what LLMs treat as a large or a small change to a caption (2026-12-19)

Draft for the PI. Nothing has been run. Inspired by metric similarity analysis (MSA; Cayco-Gajic & Pellegrino,
arXiv 2603.28764), adapted to discrete text.

## 1. Why

Alignment scores compare two spaces through the neighbourhoods of the same items. A neighbourhood is decided by which
differences between captions a representation treats as small. exp-043 and exp-048 showed that word-level
representations reach LLM-like scores. exp-050 showed that they get there with different neighbours. Partial scores
and pair accounting say *how much* is shared, not *what* the representations treat differently.

What we want to understand: **the sensitivity profile of each representation.** How far does it move a caption for
each kind of change, relative to the other kinds? And which of these differences between LLMs and word-level
representations matter for agreement with vision?

MSA's idea transfers: give two representations **the same input change** and compare the local geometry they
produce. The comparison should ignore overall scale and rotation, and it should name the input directions where they
disagree. Because the input change is identical for both representations, differences in input size cancel.

## 2. Questions

- **Q1 (main, interventional, text only).** For the same edit to the same caption, how do LLMs and word-level
  representations differ in the *relative* size they give to different kinds of change? Kinds: content (object,
  attribute, relation), wording that keeps the meaning (synonym, function word, paraphrase), and structure (role swap,
  reordering).
- **Q2 (beyond lexical statistics).** How much of an LLM's sensitivity to an edit is predicted by the edited words'
  statistics (their idf; the word-vector distance between old and new word)? Which edit types does it respond to
  beyond that?
- **Q3 (depth).** How does the profile change from the embedding layer to the layer that aligns best with vision?
- **Q4 (link to vision).** Is the LLMs' profile closer than the word-level profiles to the profile of the vision
  models, for the caption differences the images also show? This needs either natural caption differences with known
  image distances (option A2) or edited images (option A3).

## 3. The measurement (shared by A1 to A3)

For a base caption c, a set of edits e_1..e_m of known types, and a representation φ (features prepared exactly as
for alignment: mean pooling, clamp value fixed from the unedited captions, l2 rows):

- displacements d_k = φ(e_k(c)) - φ(c), and the local metric **G = DᵀD** (m x m);
- G is the Gram matrix of the local configuration {c, e_1(c), ..., e_m(c)}. Its diagonal holds each edit's squared
  distance. Its off-diagonal says whether two edits push the representation the same way. It is a finite-difference
  version of MSA's pullback metric, with edit types as the coordinate directions.

Readouts, from simplest to strongest:

- **R1 Profile (primary).** Per caption, s_k = G_kk divided by the geometric mean over k (scale-free), then the mean
  of log s_k over captions. One vector per representation, one entry per edit type. Comparison: LLM minus word-level
  baseline, entry by entry. Example of a reading: "relative to TF-IDF, LLMs put an object replacement 2x as far as a
  synonym".
- **R2 Spectral ratio (MSA).** Per caption, the generalized eigenvalues of (G_A, G_B); d = 1 - sqrt(λmin/λmax),
  averaged over captions. This gives one distance between any two representations, invariant to per-caption scale and
  rotation. From the distance matrix of all representations (LLM layers, word-level baselines): an MDS map. The top
  generalized eigenvectors name the edit combination with the largest disagreement. Reference distances: two LLMs of
  the same family, and two sets of word vectors (the paper's seed-to-seed idea).
- **R3 Off-diagonal structure.** The cosine between displacements of different edit types, e.g. do synonym edits and
  object edits move an LLM along a shared direction?
- **R4 Beyond lexical statistics (Q2).** Per edit, regress the log displacement of an LLM on (a) the idf of the
  removed and added words and (b) the word-vector cosine between them. Report the remaining effect of edit type. The
  word-level profiles are known in advance:
  - counts treat every one-word change of a caption of a given length alike, and ignore one-letter words (*a*);
  - TF-IDF scales an edit by idf;
  - word vectors scale it by the distance between the words.
  So the LLM's profile can be set against these exact shapes.

Statistics, as in exp-045: medians over captions, bootstrap over captions, t(4) over the five LLM families, the number
of LLMs (of ten) on each side. Hypotheses and readouts are fixed in the protocol before any score. No percentages of
alignment.

**Known pitfalls, handled in the design:**

1. **Degenerate directions.** Word-level representations ignore word order exactly, so structure edits give d_k = 0
   and a singular G, and the spectral ratio becomes trivially maximal. Structure edits are therefore analysed only
   *within* a representation: an LLM's role swap relative to its own object replacement. Lexical edits go into the
   between-representation comparison.
2. **Pooling artefact.** An edit that changes the number of tokens moves a mean-pooled state even when the meaning
   stays the same. Lexical edits are matched for token count where possible; token-count change is a covariate in R4.
3. **Unnatural input.** Ungrammatical edits can move an LLM for reasons that have nothing to do with meaning. Edits
   are grammatical by construction or checked: rule output is spot-checked by hand, 100 items, by the PI.
4. **Frequency confound.** A rare replacement word is a large edit for TF-IDF. Replacement words are matched to the
   original's WikiText frequency (same frequency band), and idf stays a covariate in R4.
5. **Scale-free hides a real difference.** Absolute displacement sizes are reported next to R1 and R2: an LLM may be
   less sensitive to everything (anisotropy).
6. **Anisotropy of LLM spaces.** A few large dimensions can dominate displacements. Sensitivity check: the same
   readouts after centring on the base captions' mean. Main analysis: alignment's own preparation, so that the result
   speaks to the alignment scores.

## 4. Options

### A0. Pilot on SugarCrepe++ (human-checked edits)

- **Edits:** per item, the dataset's directions: the false caption N (object, attribute or relation replaced;
  attributes or roles swapped), the expert paraphrase P2, P1 with the edited words deleted (D), and the other four
  annotators' captions of the same image (O, natural rewordings of the same scene). 4,757 items on 1,542 images.
- **Analysis:** a 3 x 3 metric (N, P2, D) per item, plus O as a natural reference. Readout: how far the false caption
  lies relative to the paraphrase, per category and representation.
- **Answers:** a first version of Q1 and Q3, with edits that are not ours.
- **Limit:** one meaning change per item, so no full profile across edit types on the same caption.
- **Cost:** about 30k captions x 10 LLMs, all layers. About 15 GPU minutes (under $0.30); analysis local.
- **Purpose:** tests the pipeline, the noise level of per-caption G, and whether profiles differ at all, before we
  build edits.

### A1. Controlled edits on COCO captions (the main option)

- **Captions:** about 2,000 COCO captions (the eval set, caption 1) where every edit type applies.
- **Edits per caption:**

  | type | example | changes |
  |---|---|---|
  | object replaced (co-hyponym, same frequency band) | dog -> cat | content |
  | attribute replaced | red -> blue | content |
  | relation replaced | on -> under, riding -> walking | content |
  | number | dog -> dogs | small content |
  | synonym | couch -> sofa | wording only |
  | function word | "a" <-> "the", "on" <-> "on top of" | wording only |
  | role swap (same words) | a dog chasing a cat -> a cat chasing a dog | structure |
  | reordering that keeps the meaning | "A dog on a couch" -> "On a couch, a dog" | structure only |
  | full shuffle | as E1 | order destroyed |

- **How edits are made:** rules (spaCy parse, WordNet co-hyponyms and synonyms, closed lists of colours, sizes and
  prepositions), checked by a grammaticality filter and the PI's spot check. An LLM generator would be more natural,
  but it brings its own model's preferences into the inputs.
- **Representations:**
  - ten LLMs, all layers;
  - their embedding layers;
  - counts, TF-IDF, five sets of word vectors (unweighted and weighted), random vectors.
- **Readouts:** R1 to R4. Answers Q1 to Q3.
- **Cost:**
  - edit generation: about a day of work, local;
  - forward passes: about 20k captions x 10 LLMs, under 30 GPU minutes (under $0.50);
  - analysis: local.

### A2. Natural caption differences, with vision as the reference (Q4, no new data)

- **Pairs:** caption pairs (i, j) of COCO-5k: each image's nearest images in every space, plus random pairs. All five
  captions per image, so that pairs of captions of the same image (image distance 0) are included.
- **Description of a pair:** which differences the two captions have, counted by class: nouns, adjectives, verbs,
  prepositions and function words that differ; synonyms (WordNet) counted apart; word order.
- **Model:** for each representation, text distance as a function of these differences; for each vision model, image
  distance as a function of the same differences.
- **Comparison:** the profiles of coefficients. Is the LLMs' profile closer to vision's than counts', TF-IDF's or the
  word vectors' profile? And on which kinds of difference? Same-image caption pairs show how much each text
  representation moves for differences in wording alone, which vision does not see at all.
- **Answers:** Q4, plus the observational side of Q1.
- **Limit:** it is correlational. Captions that differ in nouns also differ in scene, so coefficients are descriptive,
  not causal.
- **Cost:** stored features (LLMs: COCO, five captions, all layers; vision; word-level computed). One CPU pod, about an
  hour (about $0.60), or less with the LLMs' best layers only.

### A3. Edited scenes rendered as images (full cross-modal MSA, later)

- **Scenes:** synthetic scenes from scene graphs (CLEVR-like, or simple 2D renders). The same edit (change an object,
  colour, position or relation) is applied to the scene graph, so both the image and the templated caption change.
- **Comparison:** vision and text metrics on exactly the same edit directions. This is MSA in its literal form, with
  no text model inside the image generator; diffusion-made counterfactual images are avoided because the generator's
  own text encoder would shape the image side.
- **Limit:** out-of-domain images and template captions.
- **Cost:** several days of engineering. Only worth it if A1 and A2 show something to explain.

## 5. Recommendation

1. **A0 first:** cheap, validates the method on human-checked edits.
2. **Then A1 and A2 together.** A1 gives clean, interventional profiles on the text side. A2 asks whether vision cares
   about the same differences, with no new data. Agreement between the controlled profile (A1) and the natural one
   (A2) would make a result robust; disagreement is itself informative.
3. **A3 only if A1 and A2** point to a specific direction worth testing with images.

## 6. Decisions for the PI

1. Which options: A0, A1, A2, A3.
2. Edit generation in A1: rules (controlled, our recommendation), an LLM generator, or existing datasets only.
3. Primary readout: the profile R1 (simple, interpretable; our recommendation) or the spectral ratio R2 (MSA proper,
   worst-case, noisier with many edit types).
4. Dependencies: spaCy (with its small English model) and nltk are not in the lock file; adding them to the project is
   cleaner than installing them by hand on pods.
