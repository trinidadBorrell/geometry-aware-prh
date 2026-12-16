"""exp-047 pilot (exploratory, 2026-12-16). Run from the repo root."""
# Edited caption scored among all 1,542 SugarCrepe++ images' original captions: mutual 10-NN overlap and pair score; five LLMs, GloVe, counts; DINOv2
import json,re,torch,numpy as np,importlib.util,sys,pandas as pd,difflib
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
R=Path('results/exp-033-meaning-reorder'); it=json.loads((R/'items.json').read_text(encoding='utf-8'))
U=lambda x:torch.nn.functional.normalize(torch.as_tensor(np.asarray(x)).float(),dim=-1)
spec=importlib.util.spec_from_file_location('r29','experiments/exp-029-ood-word-vectors/run.py');m=importlib.util.module_from_spec(spec);sys.modules['r29']=m;spec.loader.exec_module(m)
gv,ge=m.load_glove();row={}
for i,w in enumerate(gv[1:]): row.setdefault(str(w),i)
d=pd.read_parquet('results/exp-034-coco-replication/d2.parquet',columns=['file','caption']+[f'caption_{i}' for i in range(2,6)])
caps={int(Path(r[0]).stem):list(r[1:]) for r in d.itertuples(index=False)}
SS=('swap_att','swap_obj','replace_att','replace_rel','replace_obj')
I={'swap_att':[(j,y) for j,y in enumerate(it['swap']) if 'att' in y['subset']],'swap_obj':[(j,y) for j,y in enumerate(it['swap']) if 'obj' in y['subset']]}
for s in SS[2:]: I[s]=list(enumerate(it[s]))
src=lambda s:'swap' if 'swap' in s else s
v=torch.load(R/'vit/dino.pt',weights_only=False); fl={f:i for i,f in enumerate(v['files'])}; V=U(v['layers'][:,-1]); n=len(V)
sv=V@V.T; sv.fill_diagonal_(-9); kv=sv.topk(10,1).indices
def prof(s,ix):
    s=s.clone(); s[torch.arange(len(ix)),ix]=float('nan'); s=torch.nan_to_num(s-torch.nanmean(s,1,keepdim=True)); return s/s.norm(dim=1,keepdim=True)
alltxt=[y[c] for s in it for y in it[s] for c in('P1','P2','N')]+[c for f in fl for c in caps[int(Path(f).stem)]]
cv=CountVectorizer(token_pattern=r"[a-z0-9']+").fit(alltxt); W=np.stack([ge[1+row[w]] if w in row else np.zeros(300) for w in cv.get_feature_names_out()])
ref={}
for s in SS:
    for j,y in I[s]: ref.setdefault(fl[y['filename']],(s,j,y))
assert len(ref)==n
def score(X,ix,B):
    s=X@B.T; p=(prof(s,ix)*prof(V[ix]@V.T,ix)).sum(1); s[torch.arange(len(ix)),ix]=-9; k=s.topk(10,1).indices
    return (k[:,:,None]==kv[ix][:,None,:]).any(-1).float().mean(1),p
def O(y):
    c=caps[int(Path(y['filename']).stem)]; k=max(range(5),key=lambda i:difflib.SequenceMatcher(None,c[i].lower(),y['P1'].lower()).ratio()); return [c[i] for i in range(5) if i!=k]
LL=[('Qwen__Qwen2.5-7B',25),('NousResearch__Meta-Llama-3.1-8B',25),('openlm-research__open_llama_7b',27),('bigscience__bloomz-7b1',30),('unsloth__gemma-2-9b',37)]
res={}
for name in ['counts','glove']+LL:
    lex=isinstance(name,str)
    if lex: f=lambda t:U(cv.transform(t).toarray() if name=='counts' else cv.transform(t)@W); B=f([ref[i][2]['P1'] for i in range(n)])
    else: F={s:torch.load(R/f'feats/{name[0]}__{s}.pt',weights_only=False) for s in('swap','replace_att','replace_rel','replace_obj')}; B=U(torch.stack([F[src(ref[i][0])]['P1'][name[1]][ref[i][1]].float() for i in range(n)]))
    for s in SS:
        ix=torch.tensor([fl[y['filename']] for _,y in I[s]]); js=[j for j,_ in I[s]]
        g=(lambda c:f([y[c] for _,y in I[s]])) if lex else (lambda c:U(F[src(s)][c][name[1]][js]))
        a,b=score(g('P1'),ix,B),score(g('N'),ix,B)
        e=[a[0]-b[0],a[1]-b[1]]
        if lex:
            o=[score(f([O(y)[q] for _,y in I[s]]),ix,B) for q in range(4)]; e+=[a[0]-sum(q[0] for q in o)/4,a[1]-sum(q[1] for q in o)/4]
        res.setdefault(s,{})[str(name)]=e
for s in SS:
    print(s,'n',len(I[s]))
    for w in('counts','glove'): print('   ',w,'P1-N knn %.3f (se %.3f) pair %.4f | P1-O knn %.3f pair %.4f'%(res[s][w][0].mean(),res[s][w][0].std()/len(I[s])**.5,res[s][w][1].mean(),res[s][w][2].mean(),res[s][w][3].mean()))
    for q,nm in((0,'knn'),(1,'pair')):
        z=torch.stack([res[s][str(l)][q] for l in LL]); dd=z.mean(0); e=z.mean(1); se=float(dd.std()/len(dd)**.5); sf=float(e.std()/5**.5); h=2.776*(se**2+sf**2)**.5
        print('    LLM5',nm,'P1-N %.4f [%.4f, %.4f] image se %.4f per LLM'%(dd.mean(),dd.mean()-h,dd.mean()+h,se),[round(float(t),3) for t in e])
# what do five describers agree on?
import spacy; nlp=spacy.load('en_core_web_sm',disable=['parser','ner']); rng=np.random.default_rng(0); keys=list(caps)
G={'noun':{'NOUN'},'adj+num':{'ADJ','NUM'},'verb':{'VERB'},'prep':{'ADP'}}
docs=list(nlp.pipe([c for k in keys for c in caps[k]],batch_size=512)); 
for g,P in G.items():
    L=[{t.lemma_.lower() for t in x if t.pos_ in P} for x in docs]; same=[];oth=[]
    for i in range(len(keys)):
        r=int(rng.integers(len(keys)-1)); r+=r>=i
        for a in range(5):
            if L[5*i+a]:
                same.append(np.mean([len(L[5*i+a]&L[5*i+b])/len(L[5*i+a]) for b in range(5) if b!=a])); oth.append(np.mean([len(L[5*i+a]&L[5*r+b])/len(L[5*i+a]) for b in range(5)]))
    print(g,'captions with it %.2f | repeated by another describer %.2f | by a caption of another image %.2f'%(np.mean([bool(x) for x in L]),np.mean(same),np.mean(oth)))
