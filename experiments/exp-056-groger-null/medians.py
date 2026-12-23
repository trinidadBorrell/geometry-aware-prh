import json,sys
import numpy as np
sys.path[:0]=['experiments/exp-056-groger-null','experiments/exp-045-intervals','experiments/exp-046-unimodal']
from statistic import both
import intervals as I45
from pathlib import Path
R=Path('results'); S={}
for f in [*(R/'exp-036-regime-ladder').glob('rows-s*.jsonl'),R/'exp-036-regime-ladder/rows-fixed.jsonl',R/'exp-043-lexical-ladder/ladder.jsonl']:
    for x in open(f,encoding='utf-8'):
        r=json.loads(x); s=f"{r['dataset']}/{r['set']}"
        if r.get('role','eval')!='eval' or s not in I45.SETS or not r.get('knn10_nullmax'): continue
        for m,g in (('knn10',r['knn']['10']),('knn100',r['knn']['100']),('cka',r['cka'])): S[s,r['target'],m,'/'.join(r['rung'].split('/')[-2:])]=both(float(np.max(g)),r[f'{m}_nullmax'])
W={}
for r in map(json.loads,open(R/'exp-040-beyond-words/weights.jsonl')):
    if r['vectors'] in ('wiki300','web300') and r['weights'] in ('none','wikitext'):
        for m in ('knn10','knn100','cka'): W[f"{r['dataset']}/{r['set']}",r['target'],m,r['vectors']+('_mean' if r['weights']=='none' else '_wt')]=r[m]
llms=sorted({q[3][:-7] for q in S if q[3].endswith('/intact')}); fam=[I45.family(x) for x in llms]
for m in ('knn10','knn100','cka'):
  for c in ('mean','wt'):
    for s in I45.SETS:
      o=[]
      for w in ('ours','theirs'):
        d=[]
        ref={}
        for v in I45.VISION:
            z=[S[s,v,m,f'{n}_{c}'][w] for n in ('glove','glove24','fasttext')]
            for n in ('wiki300','web300'):
                k=(s,v,m,f'{n}_{c}')
                if k in S: z.append(S[k][w])
                else:  # only our score is stored: threshold and chance level of fastText, also 300-d
                    a,q=W[k],S[s,v,m,f'fasttext_{c}']; z.append(a if w=='ours' else (a+q['mean']-q['tau'])/(1-q['tau']))
            ref[v]=np.median(z)
        i=I45.interval(np.array([np.mean([S[s,v,m,f'{x}/intact'][w]-ref[v] for v in I45.VISION]) for x in llms]),fam)
        o.append(f"{i['mean']:+.4f} [{i['lo']:+.4f},{i['hi']:+.4f}] {i['n_pos']}")
      print(f'{m:7s}{c:5s}{s:12s}',' | '.join(o))
