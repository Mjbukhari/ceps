import numpy as np, sys, json, time, scipy.sparse.linalg as spl
sys.path.insert(0,'/home/user/cheap'); import certify_v6 as C
D=np.load('film4_feats.npz'); tw=np.load('film4_twist.npy'); P=D['pairs']; NS=6
def run():
    Hd=C.build(D['F'],list(D['keys']),P,D['rms'],D['Cw'],D['imgs'],tw,None); nle=2*Hd['ns']
    H=Hd['H']; w,V=spl.eigsh(H,k=NS,sigma=float(H.diagonal().min())-200,which='LM'); o=np.argsort(w); w,V=w[o],V[:,o]
    r,c,e=Hd['Erc']; ep=Hd['epair']; assert len(ep)==len(e)
    fac=np.where(r==c,1.0,2.0); B=[]; score=np.zeros(len(P))
    for s in range(NS):
        x=np.abs(V[:,s]); con=fac*e*x[r]*x[c]; B.append(con.sum())
        m=ep>=0; np.add.at(score,ep[m],con[m])
        le=V[:nle,s]**2; mol=le[0::2]+le[1::2]
        score+=45.0*(mol[P[:,0].astype(int)]+mol[P[:,1].astype(int)])   # share of each molecule's neighbour-shift bar
    ctw=[(V[nle:,s]**2).sum() for s in range(NS)]
    return w,np.array(B),np.array(ctw),score
out=[]; t=time.time()
for target in (0,1,2,3,4,5,10,20):
    while len(C.TD)<target:
        need=target-len(C.TD); sc[list(C.TD)]=-1
        for n in np.argsort(-sc)[:need]: C.TD.add(int(n))
    w,B,ctw,sc=run()
    out.append(dict(n_td=len(C.TD),E=w.tolist(),bound=B.tolist(),ct_weight=ctw.tolist(),pairs=sorted(C.TD)))
    print(f"{len(C.TD):2d} extra TDDFT pairs: states {np.round(w/1000,3).tolist()} bounds {np.round(B).astype(int).tolist()}  CT weight {np.round(ctw,2).tolist()}  ({time.time()-t:.0f} s)",flush=True)
json.dump(out,open('adaptive.json','w'),indent=1)
