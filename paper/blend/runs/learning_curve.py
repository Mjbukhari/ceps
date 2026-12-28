import sys; sys.path.insert(0,'/home/user/work/code')
import io,contextlib,json,numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    from models import *
ALL=sorted(blocks)
def ptype(k): return kind(pidx[k])
groups={'J':[rows_J],'LE-CT':[lambda k,w=w: rows_LECT(k,w) for w in ['eA','hA','hB','eB']],'E_CT':[rows_CT],'site':[rows_site]}
def mae(train,test):
    out={}
    for g,fns in groups.items():
        errs=[]
        for fn in fns:
            pr,_=fit_predict(fn,train,test)
            errs+=[p-blocks[k]['H'][ij]*HA*1000 for (k,ij,p) in pr]
        out[g]=float(np.mean(np.abs(errs)))
    return out
# sanity: 24 training pairs -> 3 blind pairs reproduces the paper's blind MAE
print('check n=24 on blind', {g:round(v,1) for g,v in mae(TRAIN,BLIND).items()})
types={t:[k for k in TRAIN if ptype(k)==t] for t in ['PP','PT','TT']}
print({t:len(v) for t,v in types.items()})
alloc={6:(2,2,2),12:(3,5,4),18:(4,7,7)}
rng=np.random.default_rng(0); R=200
res={}
for n,(a,b,c) in alloc.items():
    vals={g:[] for g in groups}
    for r in range(R):
        tr=[]
        for t,m in zip(['PP','PT','TT'],(a,b,c)): tr+=list(rng.choice(types[t],m,replace=False))
        tr=[tuple(x) for x in tr]
        test=[k for k in ALL if k not in tr]
        m=mae(tr,test)
        for g in groups: vals[g].append(m[g])
    res[n]={g:(float(np.median(v)),float(np.percentile(v,10)),float(np.percentile(v,90))) for g,v in vals.items()}
res[24]={g:(v,v,v) for g,v in mae(TRAIN,BLIND).items()}
for n in sorted(res): print(n,{g:tuple(round(x,1) for x in v) for g,v in res[n].items()})
json.dump({str(k):v for k,v in res.items()},open('/home/user/work/runs/learning_curve.json','w'),indent=1)
