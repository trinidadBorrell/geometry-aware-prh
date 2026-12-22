# exp-053: the capability trend by vision model, neighbourhood size and measure

**Question.** Does alignment rise with LLM capability in the same way for every vision model, at every neighbourhood size and
under linear CKA? Is the trend stronger among captions that share no word (or no noun)?

No forward passes: the 19 LLMs' stored features (`/workspace/activations/<llm>/`) and exp-052's vision features.

## Design (fixed before the new scores)

- **Known before:** the k = 10 and 100 trends (exp-052), including those per vision model. New: other k and CKA for the nine LLMs outside E1.
- **Vision models:** DINOv2, DINOv3, I-JEPA, MAE, supervised ViT, CLIP; `mean4` as in exp-052 (DINOv2, MAE, I-JEPA, supervised ViT).
- **Mutual k-NN** at k/n = 0.1, 0.2, 0.5, 1, 2, 5, 10% and k = 10, 100, for all candidates and exp-052's rules (`disjoint` on the
  short sets, `noun` and `noun10` on the long ones). A rule is scored at k if at least 90% of the captions have 10 k candidates.
  Calibrated alignment: maximum over layer pairs minus the mean maximum of 20 random pairings.
- **Linear CKA**, all candidates only (it has no neighbours to restrict). Features and null as in exp-052; 20 pairings.
- **Trend:** slope on HellaSwag accuracy within families (exp-037), bootstrap over LLMs, permutation p. Slopes of different measures
  have different units, so we also report the slope divided by the mean score of the 19 LLMs, and the within-family correlation.
- **Trend with against without shared words:** paired bootstrap (the same LLMs drawn for both) of the difference of the slopes, and of the relative slopes.
- **Checks:** k = 10 and 100 against exp-052's rows; CKA of Qwen2.5-1.5B against E1's; both within 0.004.

`run.py` (GPU: `kn`, `cka`), `analyze.py` (local), `../../infra/runpod/run_exp053.sh`.

## Results (2026-12-22)

All checks passed (k-NN within .0002 of exp-052, CKA within .0001 of E1). Slopes are for the mean of four vision models trained without captions.

| k = 10 | slope, all | slope, no shared word/noun | slope / mean, all | slope / mean, no shared word/noun |
|---|---:|---:|---:|---:|
| Wikipedia, short | .087 | .081 | 1.68 | 2.26 |
| COCO | .047 | .085 | 0.56 | 1.48 |
| DOCCI | .165 | .109 | 1.13 | 1.42 |
| Wikipedia, long | .156 | .097 | 0.82 | 0.68 |

- **Vision model:** at k = 10 the slope is positive for all six, on every set, with and without shared words. Among all captions DINOv2, DINOv3 and CLIP are steepest, and I-JEPA and MAE
  have about half of DINOv2's slope and are close to each other, so I-JEPA does not stand out.
- **k/N:** positive at every k scored on three sets. On COCO not significant at 10% (all captions) and at 5% (no shared word).
- **CKA:** same trend on three sets (every vision model p < .001). On COCO .053 [-.011, .136]; positive only for the supervised ViT and CLIP.
- **Stronger without shared words?** In absolute units only on COCO at small k. Relative to the mean score yes at k = 10 on short Wikipedia, COCO and DOCCI, not on
  long Wikipedia. The gain shrinks with k, is gone on DOCCI from k/N = .2%, and reverses on COCO at 2%.
- The relative slope divides by a level that is itself lower without shared words, so a gain there is not by itself evidence of a steeper trend.
