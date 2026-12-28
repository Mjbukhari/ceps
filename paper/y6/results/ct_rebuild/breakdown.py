import numpy as np, sys, scipy.sparse.linalg as spl
sys.path.insert(0,'/home/user/cheap'); import certify_v4 as C
D=np.load('/home/user/cheap/film4_feats.npz'); tw=np.load('/home/user/cheap/film4_twist.npy')
Hd=C.build(D['F'],list(D['keys']),D['pairs'],D['rms'],D['Cw'],D['imgs'],tw,None); H=Hd['H']; nle=2*Hd['ns']
r,c,e=Hd['Erc']; cl=Hd['ecls']
def brk(x):
    x=np.abs(x); contrib=np.where(r==c,1.0,2.0)*x[r]*x[c]*e; out={}
    for k in set(cl): out[k]=contrib[cl==k].sum()
    return {k:round(v) for k,v in sorted(out.items(),key=lambda t:-t[1]) if v>2}
w,V=spl.eigsh(H,k=3,sigma=1700.,which='LM'); o=np.argsort(w); print('lowest state %.3f'%(w[o[0]]/1000),brk(V[:,o[0]]))
w,V=spl.eigsh(H,k=20,sigma=1950.,which='LM'); o=np.argsort(w)
for s in o:
    if (V[:nle,s]**2).sum()>0.5: print('exciton-like %.3f'%(w[s]/1000),'LE weight %.2f'%(V[:nle,s]**2).sum(),brk(V[:,s])); break
