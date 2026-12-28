import numpy as np, sys, json, time, scipy.sparse.linalg as spl
sys.path.insert(0,'/home/user/cheap'); import certify_v6 as C
D=np.load('film4_feats.npz'); tw=np.load('film4_twist.npy'); P=D['pairs']; NS=6
def run():
    Hd=C.build(D['F'],list(D['keys']),P,D['rms'],D['Cw'],D['imgs'],tw,None); nle=2*Hd['ns']
    H=Hd['H'][:nle,:nle].tocsr(); w,V=spl.eigsh(H,k=NS,sigma=float(H.diagonal().min())-200,which='LM'); o=np.argsort(w); w,V=w[o],V[:,o]
    r,c,e=Hd['Erc']; ep=Hd['epair']; m=(r<nle)&(c<nle); r,c,e,ep=r[m],c[m],e[m],ep[m]
    fac=np.where(r==c,1.0,2.0); B=[]; score=np.zeros(len(P))
    for s in range(NS):
        x=np.abs(V[:,s]); con=fac*e*x[r]*x[c]; B.append(con.sum())
        mm=ep>=0; np.add.at(score,ep[mm],con[mm])
        le=V[:,s]**2; mol=le[0::2]+le[1::2]; score+=50.0*(mol[P[:,0].astype(int)]+mol[P[:,1].astype(int)])
    return w,np.array(B),score
out=[]
for target in (0,5,10,20,40):
    while len(C.TD)<target:
        sc[list(C.TD)]=-1
        for n in np.argsort(-sc)[:target-len(C.TD)]: C.TD.add(int(n))
    w,B,sc=run(); out.append(dict(n_td=len(C.TD),E=w.tolist(),bound=B.tolist(),pairs=sorted(C.TD)))
    print(f"excitons only, {len(C.TD):2d} extra TDDFT pairs: states {np.round(w/1000,3).tolist()} bounds {np.round(B).astype(int).tolist()}",flush=True)
json.dump(out,open('adaptive_exc.json','w'),indent=1)
