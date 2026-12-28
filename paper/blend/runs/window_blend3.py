src=open('/home/user/work/runs/window_blend.py').read(); src=src[:src.index('ks=list(range(10))')]
exec(src)
import scipy.linalg as sla, time
LE=list(range(nLE))
# group CT configurations by pair (both directions)
grp={}
for key,v in cti.items(): grp.setdefault(frozenset(key),[]).extend(np.atleast_1d(v).tolist())
pblk=[sorted(v) for v in grp.values()]
print('pairs',len(pblk),'sizes',set(map(len,pblk)),flush=True)
def lower_block(Kidx,Qb,ks):
    Q=[i for b in Qb for i in b]; HKK=H[np.ix_(Kidx,Kidx)]; W=H[np.ix_(Kidx,Q)]; HQ=H[np.ix_(Q,Q)]
    pos=np.cumsum([0]+[len(b) for b in Qb]); Dm=np.zeros_like(HQ)
    for i in range(len(Qb)): Dm[pos[i]:pos[i+1],pos[i]:pos[i+1]]=HQ[pos[i]:pos[i+1],pos[i]:pos[i+1]]
    E=HQ-Dm; mu=np.linalg.norm(E,2) if np.any(E) else 0.0
    # rotate each pair block to its eigenbasis: H_QQ >= blockdiag(D) - mu I
    V=np.zeros_like(HQ); d=np.zeros(len(Q))
    for i in range(len(Qb)):
        w,v=np.linalg.eigh(Dm[pos[i]:pos[i+1],pos[i]:pos[i+1]]); V[pos[i]:pos[i+1],pos[i]:pos[i+1]]=v; d[pos[i]:pos[i+1]]=w
    Wr=W@V; d=d-mu
    th,U=np.linalg.eigh(HKK); out=[]
    for k in ks:
        f=lambda l: sla.eigh(HKK-(Wr/(d-l))@Wr.T,eigvals_only=True,subset_by_index=[k,k])[0]-l
        lo=th[k]-2000; hi=min(th[k],d.min()-1e-6)
        if f(hi)>=0: out.append((th[k],hi)); continue
        for _ in range(40):
            m=.5*(lo+hi)
            if f(m)>0: lo=m
            else: hi=m
        out.append((th[k],lo))
    return th,U,np.array(out),mu,Wr,d
kk=[0,1,2]
keep=[]; rest=list(range(len(pblk))); log=[]; t0=time.time()
while rest:
    K=LE+[i for b in keep for i in pblk[b]]; Qb=[pblk[b] for b in rest]
    th,U,win,mu,Wr,d=lower_block(K,Qb,kk)
    w=float((win[:,0]-win[:,1]).max()); err=float((th[kk]-lam[kk]).max())
    ok=bool(np.all((win[:,1]<=lam[kk]+1e-6)&(lam[kk]<=win[:,0]+1e-6)))
    log.append(dict(nCT=len(K)-nLE,width=w,err=err,ok=ok,mu=mu)); print(len(K)-nLE,round(w,2),round(err,2),ok,round(mu,2),round(time.time()-t0),flush=True)
    if w<=1.0: break
    # score each omitted pair by its second-order share with its own CT energies (CIPSI-type denominator)
    Q=[i for b in Qb for i in b]; Wm=H[np.ix_(K,Q)]; diag=np.diag(H)[Q]; qpos=np.cumsum([0]+[len(b) for b in Qb])
    s=np.zeros(len(Q))
    for k in kk: s+=(Wm.T@U[:,k])**2/(diag-th[k])
    sb=[s[qpos[i]:qpos[i+1]].sum() for i in range(len(rest))]
    for i in sorted(np.argsort(sb)[::-1][:5],reverse=True): keep.append(rest.pop(i))
json.dump(log,open('/home/user/work/runs/window_blend3.json','w'),indent=1)
