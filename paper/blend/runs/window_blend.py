import sys; sys.path.insert(0,'/home/user/work/code')
import io, contextlib, json, numpy as np, scipy.linalg as sla
with contextlib.redirect_stdout(io.StringIO()):
    from film import *
ref={n:dict(np.load(f'/tmp/zipdata/11/out/ref_mono_{n}rings.npz')) for n in (4,5)}
monos={m:dict(e=ref[mols[m]['n_rings']]['e']) for m in range(len(mols))}
pb={}
for p in pairs:
    k=(p['i'],p['j']); pb[k]=dict(H=blocks[k]['H'] if k in blocks else predict_block(k))
H,cti=ep.assemble(mols,range(len(mols)),pairs,monos,pb,2)
H=H*1000.0   # eV -> meV
N=H.shape[0]; nLE=200
lam=np.linalg.eigvalsh(H)
# CT pair blocks: map each pair to its CT indices
blk=[np.atleast_1d(np.array(v)) for v in cti.values()]
allCT=np.concatenate(blk)
assert sorted(allCT.tolist())==list(range(nLE,N)), (len(allCT),N)
def window(Kidx,Qidx,c,ks):
    HKK=H[np.ix_(Kidx,Kidx)]; W=H[np.ix_(Kidx,Qidx)]
    th,U=np.linalg.eigh(HKK); WW=W@W.T
    out=[]
    for k in ks:
        f=lambda l: sla.eigh(HKK-WW/(c-l),eigvals_only=True,subset_by_index=[k,k])[0]-l
        hi=min(c-1e-6,th[k]); lo=th[k]-2000.0
        assert f(lo)>0
        if f(hi)>=0: out.append((th[k],hi)); continue
        for _ in range(36):
            mid=0.5*(lo+hi)
            if f(mid)>0: lo=mid
            else: hi=mid
        out.append((th[k],lo))
    return th,U,np.array(out)
def pair_floor(Qblocks):
    # Theorem 2 floor from pair blocks: H_QQ = D + E with D the pair CT blocks
    Q=np.concatenate(Qblocks); HQQ=H[np.ix_(Q,Q)]
    pos=np.cumsum([0]+[len(b) for b in Qblocks]); n=len(Qblocks)
    Cs=[HQQ[pos[i]:pos[i+1],pos[i]:pos[i+1]] for i in range(n)]
    nz=[]
    for i in range(n):
        rows=HQQ[pos[i]:pos[i+1]]
        js=np.unique(np.searchsorted(pos,np.nonzero(np.any(rows!=0,axis=0))[0],side='right')-1)
        for j in js:
            if j!=i: nz.append((i,j,HQQ[pos[i]:pos[i+1],pos[j]:pos[j+1]]))
    xmax=min(np.linalg.eigvalsh(C)[0] for C in Cs)
    eig=[np.linalg.eigh(C) for C in Cs]
    def rho(x):
        Ri=[V@np.diag((w-x)**-0.5)@V.T for (w,V) in eig]
        M=np.zeros((n,n))
        for i,j,Eij in nz: M[i,j]=np.linalg.norm(Ri[i]@Eij@Ri[j],2)
        return max(abs(np.linalg.eigvals(M))) if n>1 else 0.0
    lam_ex=np.linalg.eigvalsh(HQQ)[0]
    hi=xmax-1e-6
    if rho(hi)<1: return hi, lam_ex
    lo=xmax-5000.0
    for _ in range(40):
        mid=0.5*(lo+hi)
        if rho(mid)<1: lo=mid
        else: hi=mid
    return lo, lam_ex
ks=list(range(10))   # ten lowest states
res={}
# 1. Frenkel model and its window, all CT omitted
LE=list(range(nLE))
cstar,cex=pair_floor(blk)
th,U,win=window(LE,list(allCT),cstar,ks)
res['frenkel']=dict(err=(th[:10]-lam[:10]).tolist(), lower=win[:,1].tolist(), floor_pair=cstar, floor_exact=cex,
    contained=bool(np.all((win[:,1]<=lam[:10]+1e-6)&(lam[:10]<=win[:,0]+1e-6))))
# 2. CT selection until max width <= tau, for the 3 lowest and the 10 lowest
def select(tau,kk):
    keep=[]; rest=list(range(len(blk))); log=[]
    while True:
        K=LE+[int(i) for b in keep for i in blk[b]]; Q=[int(i) for b in rest for i in blk[b]]
        cp,_=pair_floor([blk[b] for b in rest])
        th,U,win=window(K,Q,cp,kk)
        widths=win[:,0]-win[:,1]; true=th[kk]-lam[kk]
        ok=np.all((win[:,1]<=lam[kk]+1e-6)&(lam[kk]<=win[:,0]+1e-6))
        print(tau if False else '', len(K)-nLE, float((win[:,0]-win[:,1]).max()), flush=True); log.append(dict(nCT=len(K)-nLE,maxw=float(widths.max()),maxerr=float(true.max()),contained=bool(ok)))
        if widths.max()<=tau or not rest: return log
        W=H[np.ix_(K,Q)]; s=np.zeros(len(Q))
        for k in kk: s+=(W.T@U[:,k])**2/(cp-th[k])
        qpos=np.cumsum([0]+[len(blk[b]) for b in rest])
        sb=[s[qpos[i]:qpos[i+1]].sum() for i in range(len(rest))]
        # add the 5 highest-scoring pair blocks per step
        order=np.argsort(sb)[::-1][:10]
        for i in sorted(order,reverse=True): keep.append(rest.pop(i))
for tau in [10.0,5.0,1.0]:
    for name,kk in [('low3',[0,1,2]),('low10',ks)]:
        log=select(tau,kk); res[f'sel_{name}_tau{tau}']=log[-1]|dict(all_contained=all(l['contained'] for l in log),steps=len(log))
res['dims']=dict(N=N,nLE=nLE,nCT=N-nLE,npairs=len(blk))
res['lam_low3']=lam[:3].tolist()
json.dump(res,open('/home/user/work/runs/window_blend.json','w'),indent=1)
print(json.dumps(res,indent=1))
