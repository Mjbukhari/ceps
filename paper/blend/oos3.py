import numpy as np, itertools, re, sys, h5py
f,h5=sys.argv[1],sys.argv[2]
d=np.load(f); P,T,labs=d['P'],d['T'],list(d['labs'])
n=len(labs); N=P.shape[0]
def mols(l):
    if 'e(' in l: return {int(l[0])},'LE'
    return set(map(int,re.findall(r'(\d)[+-]',l))),'CT'
M=sorted({x for l in labs for x in mols(l)[0]}); pairs=list(itertools.combinations(M,2))
def owner(a,b):
    sa,ta=mols(labs[a]); sb,tb=mols(labs[b])
    if a==b and ta=='LE': return None
    if ta=='CT' and tb=='CT' and a!=b:
        da=dict((int(k),v) for k,v in re.findall(r'(\d)([+-])',labs[a])); db=dict((int(k),v) for k,v in re.findall(r'(\d)([+-])',labs[b]))
        ch=tuple(sorted(k for k in set(da)|set(db) if da.get(k)!=db.get(k)))
        return ch if len(ch)==2 else None
    u=tuple(sorted(sa|sb)); return u if len(u)==2 else None
mask={p:np.array([[owner(a,b)==p for b in range(n)] for a in range(n)]) for p in pairs}
lt=np.linalg.eigvalsh(T)[:,:3]
emax=lambda H:np.abs(np.linalg.eigvalsh(H)[:,:3]-lt).max(1)
X=h5py.File(h5,'r')['coordinates'][:]; Xm=X.reshape(N,len(M),-1,3)
com=np.stack([np.linalg.norm(Xm[:,p[0]-1].mean(1)-Xm[:,p[1]-1].mean(1),axis=1) for p in pairs],1)
def curve(order):
    out=[]
    for k in range(len(pairs)+1):
        H=P.copy()
        for c in range(N):
            for j in order[c,:k]: H[c][mask[pairs[j]]]=T[c][mask[pairs[j]]]
        out.append(emax(H).mean())
    return np.round(out,2)
print('COM rule  ',curve(np.argsort(com,1)))
# exhaustive best for k=1,2
best=[]
for k in (1,2):
    vals=[]
    for sub in itertools.combinations(range(len(pairs)),k):
        H=P.copy()
        for j in sub: H[:,mask[pairs[j]]]=T[:,mask[pairs[j]]]
        vals.append(emax(H))
    best.append(np.min(np.stack(vals,1),1).mean().round(2))
print('best k=1,2',best)
# oracle: rank by true single-pair effect
eff=[]
for j,p in enumerate(pairs):
    H=P.copy(); H[:,mask[p]]=T[:,mask[p]]; eff.append(emax(H))
eff=np.stack(eff,1)
print('greedy-oracle (true single effect)',curve(np.argsort(eff,1)))
# a certificate-like ranking with true error E=T-P on pair block (eta with true errors, upper reference)
U=np.linalg.eigh(P)[1][:,:,:3]; Pk=U@U.transpose(0,2,1)
eta=np.stack([np.linalg.norm(((T-P)*mask[p])@Pk,axis=(1,2))**2 for p in pairs],1)
print('eta with true errors',curve(np.argsort(-eta,1)))
