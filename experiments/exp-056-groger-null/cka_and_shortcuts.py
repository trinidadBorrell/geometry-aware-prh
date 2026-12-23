import json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path[:0]=['experiments/exp-045-intervals','experiments/exp-046-unimodal']
import intervals as I45
from analyze import A37,trend
R=Path('results'); VIS=I45.VISION; SETS=I45.SETS
jl=lambda p:[json.loads(x) for x in open(p,encoding='utf-8')]
print('== CKA slope on HellaSwag, 19 LLMs, null mean from B=20 (200 for the ten); theirs with tau = mean + d')
bench=json.loads((R/'exp-037-capability-panel/analysis_fixed/results.json').read_text())['bench']['hellaswag']
C={}
for f in [R/'exp-053-trend-breakdown/b/cka.jsonl',*(R/'exp-054-embedding-models').glob('[ab]/cka.jsonl'),R/'exp-052-word-disjoint/cka.jsonl']:
    if f.exists():
        for r in jl(f): C[r['set'],r['vision'],r['rep']]=(r['raw'],r['null'])
for f in (R/'exp-036-regime-ladder').glob('rows-s*.jsonl'):
    for r in jl(f):
        if r.get('role','eval')=='eval' and r['rung'].endswith('/intact'): C[f"{r['dataset']}/{r['set']}",r['target'],'llm/'+r['rung'][:-7]]=(float(np.max(r['cka'])),float(np.mean(r['cka_nullmax'])))
short={m.split('/')[1]:m for m in bench}
for s in SETS:
    ms=[m for m in sorted(bench) if all((s,v,q) in C for v in VIS for q in [f'llm/{m}'])]
    if len(ms)<19:
        ms=[m for m in sorted(bench) if all((s,v,f'llm/{m}') in C or (s,v,'llm/'+m.split('/')[1]) in C for v in VIS)]
    g=lambda v,m:C.get((s,v,f'llm/{m}')) or C[s,v,'llm/'+m.split('/')[1]]
    x=np.array([bench[m] for m in ms]); fam=np.array([A37.family(m) for m in ms]); o=[]
    for lab,fn in (('uncalibrated',lambda a,b:a),('ours',lambda a,b:a-b),('theirs d=.0002',lambda a,b:(a-b-.0002)/(1-b-.0002)),('theirs d=.0006',lambda a,b:(a-b-.0006)/(1-b-.0006))):
        t=trend(np.array([np.mean([fn(*g(v,m)) for v in VIS]) for m in ms]),x,fam); o.append(f"{lab} {t['slope']:+.3f} [{t['ci'][0]:+.3f},{t['ci'][1]:+.3f}] p {t['p']:.4f}")
    print(' ',s,len(ms),' | '.join(o))
print('== k/N by vision model: analytic chance of one pair against the null of the maximum (DINOv2, where both exist)')
A=defaultdict(dict)
for r in jl(R/'exp-044-neighbourhood-size/rows.jsonl'):
    if r['target']=='dinov2g':
        m=[np.max(g) for g in r['grid']]; A[r['dataset']+'/'+r['set']][r['rep']]=(np.array(m)-np.array(r['nullmax']),np.array(m)-np.array(r['ks'])/(r['n']-1))
for s,e in A.items():
    o=[]
    for j in (0,1):
        q=e['tfidf_wt'][j]/np.median([v[j] for k,v in e.items() if '/' in k],0); o.append(f"{q[0]:.3f}->{q[-1]:.3f} drop {q[0]-q[-1]:.3f}")
    print(' ',s,'null of max',o[0],'| analytic',o[1])
print('== text-text agreement: null of the maximum minus chance of one pair, all captions (the no-word columns use the latter)')
T=[r for r in jl(R/'exp-054-embedding-models/text.jsonl')]
for s in sorted({r['set'] for r in T}):
    z=[r['null']-10/(r['n']-1) for r in T if r['set']==s and r['condition']=='all']; print(' ',s,f"{np.median(z):.5f} median, {max(z):.5f} largest")
print(' conditions',{(r['set'],r['condition'],round(r['null'],5)) for r in T if r['condition']!='all'})
