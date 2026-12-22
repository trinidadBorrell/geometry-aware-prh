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
