import pandas as pd, numpy as np, h5py, re, itertools, sys
root=sys.argv[1]; pre=sys.argv[2]   # e.g. oPrTet
def load(f):
    d=pd.read_csv(f); a,b=d.columns[0],d.columns[1]
    labs=sorted(set(d[a])|set(d[b]),key=lambda s:(0 if 'e(' in s else 1,s))
    idx={l:i for i,l in enumerate(labs)}
    n=len(labs); N=d.shape[1]-2
    H=np.zeros((N,n,n))
    for _,r in d.iterrows():
        H[:,idx[r[a]],idx[r[b]]]=r.values[2:].astype(float)
    return labs,H
lp,P=load(f'{root}/{pre}-pred-h.csv'); lt,T=load(f'{root}/{pre}-targ-h.csv')
assert lp==lt, (lp,lt)
labs=lp; n=len(labs)
print('labels',labs, 'sym err pred',np.abs(P-P.transpose(0,2,1)).max(),'targ',np.abs(T-T.transpose(0,2,1)).max())
def mols(l):
    if 'e(' in l: return {int(l[0])},'LE'
    m=re.findall(r'(\d)[+-]',l); return set(map(int,m)),'CT'
M=sorted({x for l in labs for x in mols(l)[0]})
pairs=list(itertools.combinations(M,2))
# assign element (a,b) to a pair
def owner(a,b):
    sa,ta=mols(labs[a]); sb,tb=mols(labs[b])
    if a==b and ta=='LE': return None
    if ta=='CT' and tb=='CT' and a!=b:
        # CT-CT hop: the two molecules that change
        la=re.findall(r'(\d)([+-])',labs[a]); lb=re.findall(r'(\d)([+-])',labs[b])
        da=dict((int(k),v) for k,v in la); db=dict((int(k),v) for k,v in lb)
        ch={k for k in set(da)|set(db) if da.get(k)!=db.get(k)}
        return tuple(sorted(ch)) if len(ch)==2 else ('3b',tuple(sorted(ch)))
    u=sa|sb
    return tuple(sorted(u)) if len(u)==2 else ('3b',tuple(sorted(u)))
own=[[owner(a,b) for b in range(n)] for a in range(n)]
other=sorted({str(o) for r in own for o in r if o is not None and o not in pairs})
print('pairs',pairs,'non-pair owners',other)
def low3(H): return np.linalg.eigvalsh(H)[...,:3]
Et=low3(T)
def err(H): return np.abs(low3(H)-Et).mean()
print('baseline lowest-3 err',err(P))
mask={p:np.array([[own[a][b]==p for b in range(n)] for a in range(n)]) for p in pairs}
Hall=P.copy()
for p in pairs: Hall[:,mask[p]]=T[:,mask[p]]
print('all pairs replaced',err(Hall))
# distances
h=h5py.File(f'{root}/{pre}.h5','r'); X=h['coordinates'][:]*10  # nm->A?
nat=X.shape[1]//len(M)
print('coord sample range',X.min(),X.max())
Xm=X.reshape(X.shape[0],len(M),nat,3)
com={p:np.linalg.norm(Xm[:,p[0]-1].mean(1)-Xm[:,p[1]-1].mean(1),axis=1) for p in pairs}
nea={p:np.array([np.min(np.linalg.norm(Xm[c,p[0]-1][:,None]-Xm[c,p[1]-1][None],axis=2)) for c in range(X.shape[0])]) for p in pairs}
np.savez(f'/tmp/{pre}_parsed.npz',P=P,T=T,labs=labs)
for name,D in [('COM',com),('nearest',nea)]:
    out=[]
    Dm=np.stack([D[p] for p in pairs],1)
    order=np.argsort(Dm,1)
    for k in range(len(pairs)+1):
        H=P.copy()
        for c in range(P.shape[0]):
            for j in order[c,:k]:
                H[c][mask[pairs[j]]]=T[c][mask[pairs[j]]]
        out.append(round(err(H),2))
    print(name,'rule',out)
# true single-pair effect & oracle eta using true error (upper bound)
eff=np.zeros((P.shape[0],len(pairs)))
for j,p in enumerate(pairs):
    H=P.copy(); H[:,mask[p]]=T[:,mask[p]]
    eff[:,j]=np.abs(low3(H)-Et).mean(1)
base=np.abs(low3(P)-Et).mean(1)
gain=base[:,None]-eff
print('frac where best single pair is nearest-COM pair', np.mean(np.argmax(gain,1)==np.argmin(np.stack([com[p] for p in pairs],1),1)))
