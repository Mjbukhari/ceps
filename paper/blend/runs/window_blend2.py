src=open('/home/user/work/runs/window_blend.py').read(); src=src[:src.index('ks=list(range(10))')]
exec(src)
import time
LE=list(range(nLE))
print('nblocks',len(blk),'sizes',set(len(b) for b in blk),flush=True)
c0,ce=pair_floor(blk)
th,U,win=window(LE,list(allCT),c0,[0,1,2])
print('Frenkel theta-lam',np.round(th[:3]-lam[:3],1),'lower',np.round(win[:,1]-lam[:3],1),'floor',round(c0,1),'exact HQQ min',round(ce,1),flush=True)
def run(score,kk,taus,step=10):
    keep=[]; rest=list(range(len(blk))); out=[]; t0=time.time()
    while True:
        K=LE+[int(i) for b in keep for i in blk[b]]; Q=[int(i) for b in rest for i in blk[b]]
        cp,_=pair_floor([blk[b] for b in rest]) if rest else (1e9,0)
        th,U,win=window(K,Q,cp,kk) if rest else (None,None,None)
        if not rest: break
        w=float((win[:,0]-win[:,1]).max()); err=float((th[kk]-lam[kk]).max())
        ok=bool(np.all((win[:,1]<=lam[kk]+1e-6)&(lam[kk]<=win[:,0]+1e-6)))
        out.append((len(K)-nLE,w,err,ok,cp)); print(score,len(K)-nLE,round(w,2),round(err,2),ok,round(cp,1),round(time.time()-t0),flush=True)
        if w<=min(taus) : break
        Wm=H[np.ix_(K,Q)]; qpos=np.cumsum([0]+[len(blk[b]) for b in rest]); diag=np.diag(H)[Q]
        s=np.zeros(len(Q))
        for k in kk:
            den=(cp-th[k]) if score=='floor' else (diag-th[k])
            s+=(Wm.T@U[:,k])**2/den
        sb=[s[qpos[i]:qpos[i+1]].sum() for i in range(len(rest))]
        for i in sorted(np.argsort(sb)[::-1][:step],reverse=True): keep.append(rest.pop(i))
    return out
res={'frenkel':dict(err=(th[:3]-lam[:3]).tolist(),lower_gap=(lam[:3]-win[:,1]).tolist(),floor=c0,floor_exact=ce)}
res['own']=run('own',[0,1,2],[1.0])
json.dump(res,open('/home/user/work/runs/window_blend2.json','w'),indent=1)
res['floor']=run('floor',[0,1,2],[1.0])
json.dump(res,open('/home/user/work/runs/window_blend2.json','w'),indent=1)
