import numpy as np, pickle, json, scipy.linalg as sla, time
H=np.load('/home/user/work/rebuild/H_blend.npy')*1000.0; cti=pickle.load(open('/home/user/work/rebuild/cti.pkl','rb'))
N=H.shape[0]; nLE=200; lam=np.linalg.eigvalsh(H); kk=[0,1,2]
grp={}
for key,v in cti.items(): grp.setdefault(frozenset(key),[]).extend(np.atleast_1d(v).tolist())
pblk=[sorted(v) for v in grp.values()]
def bounds(Kidx,Qb,mode):
    Q=[i for b in Qb for i in b]; HKK=H[np.ix_(Kidx,Kidx)]; W=H[np.ix_(Kidx,Q)]; HQ=H[np.ix_(Q,Q)]
    if mode=='scalar':
        c=np.linalg.eigvalsh(HQ)[0]; Wr=W; d=np.full(len(Q),c); mu=0.0
    else:
        pos=np.cumsum([0]+[len(b) for b in Qb]); Dm=np.zeros_like(HQ)
        for i in range(len(Qb)): Dm[pos[i]:pos[i+1],pos[i]:pos[i+1]]=HQ[pos[i]:pos[i+1],pos[i]:pos[i+1]]
        E=HQ-Dm; mu=np.linalg.norm(E,2) if np.any(E) else 0.0
        V=np.zeros_like(HQ); d=np.zeros(len(Q))
        for i in range(len(Qb)):
            w,v=np.linalg.eigh(Dm[pos[i]:pos[i+1],pos[i]:pos[i+1]]); V[pos[i]:pos[i+1],pos[i]:pos[i+1]]=v; d[pos[i]:pos[i+1]]=w
        Wr=W@V; d=d-mu
    th,U=np.linalg.eigh(HKK); lo_b=[]
    for k in kk:
        f=lambda l: sla.eigh(HKK-(Wr/(d-l))@Wr.T,eigvals_only=True,subset_by_index=[k,k])[0]-l
        lo=th[k]-3000; hi=min(th[k],d.min()-1e-6)
        if f(hi)>=0: lo_b.append(hi); continue
        for _ in range(40):
            m=.5*(lo+hi)
            if f(m)>0: lo=m
            else: hi=m
        lo_b.append(lo)
    return th,U,np.array(lo_b),mu
LE=list(range(nLE)); keep=[]; rest=list(range(len(pblk))); log=[]; t0=time.time()
while rest:
    K=LE+[i for b in keep for i in pblk[b]]; Qb=[pblk[b] for b in rest]
    th,U,lb,mu=bounds(K,Qb,'block'); _,_,ls,_=bounds(K,Qb,'scalar')
    up=th[kk]; err=float((up-lam[kk]).max())
    ent=dict(nCT=len(K)-nLE,err=err,w_block=float((up-lb).max()),w_scalar=float((up-ls).max()),mu=float(mu),
             ok_block=bool(np.all((lb<=lam[kk]+1e-6)&(lam[kk]<=up+1e-6))),ok_scalar=bool(np.all((ls<=lam[kk]+1e-6)&(lam[kk]<=up+1e-6))))
    log.append(ent); print(ent,round(time.time()-t0),flush=True)
    if ent['w_block']<=0.5: break
    Q=[i for b in Qb for i in b]; Wm=H[np.ix_(K,Q)]; diag=np.diag(H)[Q]; qpos=np.cumsum([0]+[len(b) for b in Qb])
    s=np.zeros(len(Q))
    for k in kk: s+=(Wm.T@U[:,k])**2/(diag-th[k])
    sb=[s[qpos[i]:qpos[i+1]].sum() for i in range(len(rest))]
    for i in sorted(np.argsort(sb)[::-1][:5],reverse=True): keep.append(rest.pop(i))
json.dump(dict(lam=lam[:3].tolist(),log=log),open('/home/user/work/rebuild/win2.json','w'),indent=1)
