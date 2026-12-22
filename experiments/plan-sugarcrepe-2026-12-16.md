# Plan: objects against attributes, relations and binding (exp-047)

Written 2026-12-16. **Approved and run on 2026-12-16; results in `exp-047-objects-binding/README.md`.** Pilot: `pilot.py` there, exploratory.
Replaces the earlier proposal of the same day (crossed paraphrases, P3, linear map, reference bank), which the PI dropped. No new captions, no annotation.

## 1. Claim under test

**Alignment between LLMs and vision models follows which objects a caption names. Attributes, relations and who-has-what contribute little.**

"Replace attribute" and "swap attribute" are different tests, and we keep them apart:

| | Objects | Attributes | Relations |
|---|---|---|---|
| **Content:** is the right one named? | replace_obj, 1,652 items | replace_att, 788 | replace_rel, 1,406 |
| **Binding:** is it attached to the right thing? | – | swap_att, 666 | swap_obj (who does what, what is where), 245 |

Word-level baselines can notice content. They are blind to binding whenever the words are the same.

## 2. Pilot: five LLMs, DINOv2, mutual 10-NN, one item per image

Loss when the caption is replaced by its false version; 95% interval over images and LLM families.

| | images | LLMs | GloVe (unweighted) | Word counts |
|---|---:|---|---:|---:|
| object replaced | 823 | **+.068 [.054, .081]** | +.035 | +.033 |
| relation replaced | 777 | +.006 [-.003, .014] | +.001 | +.007 |
| attribute replaced | 524 | +.005 [-.003, .013] | -.000 | +.004 |
| roles swapped | 184 | +.017 [-.004, .039] | +.002 | -.002 |
| attributes swapped | 593 | +.003 [-.006, .011] | +.001 | +.002 |

- The object effect is over ten times the attribute effect. The small effects are now bounded (at most about .014), not just "not significant".
- Role swaps are the open case: positive for all five LLMs, few images. All items and ten LLMs matter most here.

**What five people agree on** (COCO, 5,000 images): another describer repeats 42% of a caption's nouns, 18% of its adjectives and numbers, 26% of its verbs. Between unrelated images: 2-3%.
Prepositions: 36%, but 22% between unrelated images. So people agree mostly on objects, which may be why alignment follows them.

## 3. Study A: SugarCrepe++, every item

- **All 4,757 items**, 1,542 images (the paper uses 2,901). Several items of one image are averaged first; intervals resample images.
- **One common setting.** The five categories have 224 to 823 images, and mutual k-NN depends on that number, so the paper's scores cannot be compared across them.
  Here an edited caption looks for its neighbours among the original captions of all 1,542 SugarCrepe++ images. These are the dataset's own images, not an outside bank.
  It also removes the artefact of replacing all captions at once. The paper's old set-level scoring is kept as a check.
- **Layers:** each LLM's best pair on the original captions, the same for all edits.
- **Human yardstick:** replace the caption by each of the other four people's captions (O), scored the same way. How does a false object compare with a different, true description?
- **Is it the kind of word, or the size of the edit?** Repeat on (a) one-word edits only, (b) items whose changed word really is a noun, an adjective or number, a verb or preposition (110 "attribute" items change only nouns), (c) the 353 images that occur in all three replace sets.
- **Remove instead of replace:** delete the edited word. A missing object against a wrong object links directly to the noun study.

## 4. Study B: five people's captions as natural variation

**Already done (exp-042, exp-040):** the score of a whole caption set hardly depends on who wrote it (at most .005 over the five, in exp-042); one LLM on two people's captions agrees with itself only about as much as with DINOv2.

**New, per image:**
1. **Spread:** how much does an image's score vary over its five captions, for each LLM and baseline? Do they agree on which caption is better?
2. **What makes a caption better?** Compare captions of the *same* image: does the one naming more of the objects that the other four people name align better? The same for attributes, verbs and prepositions, controlling for length. One regression with a term per image, 25,000 captions.

This is the natural counterpart of study A: no edited captions and no generated text. It is correlational.

## 5. Study C: the noun study, with LLMs, on COCO

Until now LLMs read nouns-only captions only on long Wikipedia captions (two LLMs). On COCO only baselines were scored.

| Keep | Remove |
|---|---|
| nouns | nouns |
| nouns + adjectives and numbers | adjectives and numbers |
| nouns + verbs and prepositions | verbs and prepositions |

- 5,000 images, ten LLMs, all baselines. Each condition has a control that removes as many *random* words (two draws).
- Scored as in the main paper: calibrated, own best layers.
- Limit: such captions are ungrammatical, so losses are upper bounds. Studies A and B do not have this problem.

## 6. Shared settings

- Ten LLMs; DINOv2 (primary), MAE, I-JEPA, supervised ViT, CLIP.
- Word counts, TF-IDF, five sets of word vectors, unweighted and weighted. Weighting matters: in the paper's set-level scoring, weighted GloVe loses .094 for a replaced object, as much as LLMs.
- Mutual k-NN at k = 10 (primary) and 100; CKA where a whole set is scored.
- **Primary tests (Holm):** object - attribute, object - relation, attribute swap, role swap. DINOv2, mean over ten LLMs, interval as in exp-045.

## 7. Reading the results (fixed now)

| Result | Conclusion |
|---|---|
| Object far above attribute and relation in A, and nouns lead in B and C | alignment follows the objects named |
| Weighted word vectors lose as much as LLMs for objects | this needs no language model |
| Swap interval includes 0 | no effect detected; we report the largest effect compatible with the data |
| Role swap above 0 | a small contextual contribution that no word-level baseline can have |
| Effects shrink with matched edit size | it was the size of the edit, not the kind of word; we say so |

We claim nothing about what LLMs "understand", only about what alignment is sensitive to. A small effect can also come from the vision model.

## 8. Work and cost

| Step | Where | Estimate |
|---|---|---|
| Protocol entry, code, tests | local | no cost |
| Baselines, study B regression on baselines | local | no cost |
| LLM features and scores for A, B, C | one RTX PRO 4500, $0.72/h | 3 to 5 h, $2 to $4; stop at $6 |
| Tables, one figure, README | local | no cost |

B reuses stored LLM features if they are still on the volume.

## 9. In the paper

Replaces section 4.6 ("The gain follows form more than meaning") and its claim about paraphrases, in the introduction, discussion and conclusion too. The noun section moves from the appendix into this result.
One main figure: loss per category for LLMs and baselines, with the human yardstick. I would draft it after you have seen the results.
