# exp-057: variation over candidate draws, and what is left of word counts at tau = 0 (2026-12-23)

exp-055 scores each caption against 1,000 random permitted captions: five draws at k = 10, one at k = 100. Are the intervals too narrow because of that? And why are word counts not at zero when no content word is shared?

Setup: COCO caption 1, tau = 0, 25 independent draws; one LLM per family at the layers kept in exp-049 (which include exp-055's best cells); four vision models; exp-055's code. Local GPU, about 5 minutes. The null (20 pairings) was recomputed for the first two draws only; it differs by at most .0003 between them.

    python run.py --draws 2; python run.py --draws 25 --perms 0; python analyze.py

**Check:** mean over draws against exp-055's LLM scores: within .0007 (k = 10) and .0016 (k = 100).

**Draws.** SD of a score over single draws: at most .0016 (k = 10; .0007 for five draws) and .0006 (k = 100). LLMs minus word counts: .0005 with five draws, .0003 with one at k = 100; interval half-widths .009 and .011. At k = 10 the image component already contains the draws. Adding them again, scaled by the number of counting captions, widens no interval by more than 3%. Measured on COCO only; other sets by scaling.

**Found on the way.** exp-055's k = 100 intervals cover LLM families only. With COCO's image component, scaled, the printed ones widen by up to 1.6 times (DOCCI, tau = .03); all 44 contrasts with word counts and TF-IDF still exclude zero.

**Residual of word counts.** Permitted pairs that share any word: 43% (COCO), 35% (short Wikipedia); without sklearn's stop words .26% and .22%. COCO scores: .0045 to .0035 at k = 10, .0081 to .0013 at k = 100. The words left are prepositions missing from sklearn's list (about half; *near* alone 45%) and forms tagged differently (*standing*). Counts of the restricted lemmas: at most .0001. Scores of these variants were computed on COCO only.
