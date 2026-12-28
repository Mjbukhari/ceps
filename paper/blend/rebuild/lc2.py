import sys; sys.path.insert(0,'/home/user/work/rebuild')
import json,numpy as np
from models2 import *
ALL=sorted(blocks); G=['J','LE-CT','E_CT','site']
def mae(train,test):
    d={g:[] for g in G}
    for e in ELEM:
        c=cls(*e)
        if c not in d: continue
        pr,_=fit_predict(generic2(*e),train,test); d[c]+=[p-blocks[k]['H'][e]*HA*1000 for (k,ij,p) in pr]
    return {g:float(np.mean(np.abs(v))) for g,v in d.items()}
types={t:[k for k in TRAIN if kind(pidx[k])==t] for t in ['PP','PT','TT']}
alloc={6:(2,2,2),12:(3,5,4),18:(4,7,7)}
rng=np.random.default_rng(0); res={}
for n,a in alloc.items():
    V={g:[] for g in G}
    for r in range(200):
        tr=[tuple(x) for t,m in zip(['PP','PT','TT'],a) for x in rng.choice(types[t],m,replace=False)]
        m=mae(tr,[k for k in ALL if k not in tr])
        for g in G: V[g].append(m[g])
    res[n]={g:[float(np.median(v)),float(np.percentile(v,10)),float(np.percentile(v,90))] for g,v in V.items()}
res[24]={g:[v,v,v] for g,v in mae(TRAIN,BLIND).items()}
json.dump({str(k):v for k,v in res.items()},open('/home/user/work/rebuild/learning_curve2.json','w'),indent=1)
for n in sorted(res): print(n,{g:tuple(round(x,1) for x in v) for g,v in res[n].items()})
