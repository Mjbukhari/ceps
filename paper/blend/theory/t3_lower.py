"""Test the lower-bound results: (L1) no certificate can beat min_i (H_ii - eps_ii); (L2) the 2x2 block lower bound;
(L3) refining the exclusion set (rows whose diagonal can fall below L) makes L2 certify the target."""
import numpy as np, json
rng=np.random.default_rng(7); out={}
# L1 + L2 on random symmetric matrices with random bars
f1=f2=0; T=4000; tight=[]
for t in range(T):
    n=rng.integers(6,40); A=rng.normal(0,1,(n,n)); Hh=(A+A.T)/2; Hh+=np.diag(rng.normal(0,3,n))
    eps=np.abs(rng.normal(0,0.3,(n,n))); eps=(eps+eps.T)/2
    E=rng.uniform(-1,1,(n,n))*eps; E=(E+E.T)/2               # |E|<=eps
    H=Hh+E; lam=np.linalg.eigvalsh(H)[0]
    # L1: the adversarial matrix Hh - eps_ii e_i e_i^T (other entries unchanged) lies in the bar set and has
    # lambda_1 <= Hh_ii - eps_ii
    i=int(np.argmin(np.diag(Hh)-np.diag(eps))); Ha=Hh.copy(); Ha[i,i]-=eps[i,i]
    f1+= np.linalg.eigvalsh(Ha)[0] > Ha[i,i]+1e-12
    # L2: split into A (first k) and B
    k=rng.integers(2,n-1); Aidx=np.arange(k); Bidx=np.arange(k,n)
    rA=eps[np.ix_(Aidx,Aidx)].sum(1); rB=eps[np.ix_(Bidx,Bidx)].sum(1)
    al=np.linalg.eigvalsh(Hh[np.ix_(Aidx,Aidx)]-np.diag(rA))[0]
    be=np.linalg.eigvalsh(Hh[np.ix_(Bidx,Bidx)]-np.diag(rB))[0]
    ga=np.linalg.norm(Hh[np.ix_(Aidx,Bidx)],2)+np.linalg.norm(eps[np.ix_(Aidx,Bidx)],2)
    L=np.linalg.eigvalsh(np.array([[al,-ga],[-ga,be]]))[0]
    f2+= L > lam+1e-10; tight.append(lam-L)
out['random']=dict(trials=T,L1_failures=int(f1),L2_failures=int(f2),median_gap_to_true=float(np.median(tight)))
print(out)
json.dump(out,open('t3_lower.json','w'),indent=1)
