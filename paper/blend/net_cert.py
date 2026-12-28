import numpy as np, pandas as pd, itertools, re, h5py, json
from scipy.stats import spearmanr
ref=pd.read_csv('/tmp/oos/oos-perylene/PrDim-test-reference.csv',index_col=0); pr=pd.read_csv('/tmp/oos/oos-perylene/PrDim-test-predicted.csv',index_col=0)
rms=lambda c: float(np.sqrt(((pr[c]-ref[c])**2).mean()))
S={'LE':rms('1e(1)'),'CT':rms('1+2-'),'J':rms('1e(1)2e(1)'),'LECT':float(np.sqrt((((pr['1e(1)1+2-']-ref['1e(1)1+2-'])**2).mean()+((pr['1e(1)1-2+']-ref['1e(1)1-2+'])**2).mean())/2))}
print('scales (meV)',{k:round(v,1) for k,v in S.items()})
d=np.load('/tmp/oPrTet_parsed_al.npz'); P,T,labs=d['P'],d['T'],[str(x) for x in d['labs']]
n=len(labs); N=P.shape[0]
def mols(l):
    if 'e(' in l: return {int(l[0])},'LE'
    return set(map(int,re.findall(r'(\d)[+-]',l))),'CT'
M=[1,2,3,4]; pairs=list(itertools.combinations(M,2))
inp=lambda a,p: mols(labs[a])[0]<=set(p)
mask={p:np.array([[inp(a,p) and inp(b,p) for b in range(n)] for a in range(n)]) for p in pairs}
def etype(a,b):
    ta=mols(labs[a])[1]; tb=mols(labs[b])[1]
    if a==b: return ta
    if ta=='LE' and tb=='LE': return 'J'
    if ta!=tb: return 'LECT'
    return None
def fitlin(cols):
    e=np.concatenate([np.abs(pr[c]-ref[c]) for c in cols]); a=np.concatenate([np.abs(pr[c]) for c in cols])
    co=np.linalg.lstsq(np.c_[np.ones(len(a)),a],e,rcond=None)[0]; return max(co[0],0.5),co[1]
LIN={'J':fitlin(['1e(1)2e(1)']),'LECT':fitlin(['1e(1)1+2-','1e(1)1-2+'])}
print('linear scales',LIN)
T_=np.empty((n,n),dtype=object)
for a in range(n):
    for b in range(n): T_[a,b]=etype(a,b)
Sm=np.zeros((N,n,n))
for a in range(n):
    for b in range(n):
        t=T_[a,b]
        if t in ('LE','CT'): Sm[:,a,b]=S[t]
        elif t in LIN: Sm[:,a,b]=LIN[t][0]+LIN[t][1]*np.abs(P[:,a,b])
w,U=np.linalg.eigh(P); X=U[:,:,:3]
eta=np.zeros((N,6))
for j,p in enumerate(pairs):
    m=mask[p]
    for k in range(3):
        xx=X[:,:,k][:,:,None]*X[:,:,k][:,None,:]
        eta[:,j]+=(((Sm*m[None])**2)*xx**2).sum((1,2))   # sum over ordered (a,b) gives factor 2 off-diag in amplitude^2? keep as sum
lt=np.linalg.eigvalsh(T)[:,:3]
emax=lambda H:np.abs(np.linalg.eigvalsh(H)[:,:3]-lt).max(1)
e0=emax(P)
gain=np.zeros((N,6)); eff=np.zeros((N,6)); l0=np.linalg.eigvalsh(P)[:,:3]
for j,p in enumerate(pairs):
    H=P.copy(); H[:,mask[p]]=T[:,mask[p]]; gain[:,j]=e0-emax(H); eff[:,j]=np.abs(np.linalg.eigvalsh(H)[:,:3]-l0).mean(1)
h=h5py.File('/tmp/oos/oos-perylene/oPrTet.h5','r'); X3=h['coordinates'][:]*10; Xm=X3.reshape(N,4,-1,3)
near=np.stack([np.linalg.norm(Xm[:,p[0]-1][:,:,None]-Xm[:,p[1]-1][:,None],axis=3).min((1,2)) for p in pairs],1)
com=np.stack([np.linalg.norm(Xm[:,p[0]-1].mean(1)-Xm[:,p[1]-1].mean(1),axis=1) for p in pairs],1)
def curve(order):
    out=[]
    for k in range(7):
        H=P.copy()
        for c in range(N):
            for j in order[c,:k]: H[c][mask[pairs[j]]]=T[c][mask[pairs[j]]]
        out.append(emax(H))
    return np.array(out)
oc=np.argsort(-eta,1); on=np.argsort(near,1)
CC=curve(oc); CN=curve(on); cc=CC.mean(1); cn=CN.mean(1)
print('cert (mine) curve',cc.round(2)); print('nearest curve',cn.round(2))
rho_all=spearmanr(eta.ravel(),eff.ravel()).correlation; rho_d=spearmanr(-near.ravel(),eff.ravel()).correlation
within=np.nanmean([spearmanr(eta[c],eff[c]).correlation for c in range(N)]); within_d=np.nanmean([spearmanr(-near[c],eff[c]).correlation for c in range(N)])
best1=np.mean(np.argmax(eta,1)==np.argmax(eff,1)); bestd=np.mean(np.argmin(near,1)==np.argmax(eff,1))
print('rho all',round(rho_all,2),'dist',round(rho_d,2),'within',round(within,2),'dist',round(within_d,2),'top pick is best',round(best1,2),'dist',round(bestd,2))
# per-state signed errors after k=2 certificate
H2=P.copy()
for c in range(N):
    for j in oc[c,:2]: H2[c][mask[pairs[j]]]=T[c][mask[pairs[j]]]
np.savez('/tmp/net_cert.npz',eta=eta,gain=gain,eff=eff,near=near,com=com,cc=cc,cn=cn,CC=CC,CN=CN,rho=[rho_all,rho_d,within,within_d,best1,bestd],
  err0=np.linalg.eigvalsh(P)[:,:4]-np.linalg.eigvalsh(T)[:,:4],err2=np.linalg.eigvalsh(H2)[:,:4]-np.linalg.eigvalsh(T)[:,:4],S=[S['LE'],S['CT'],S['J'],S['LECT']])
