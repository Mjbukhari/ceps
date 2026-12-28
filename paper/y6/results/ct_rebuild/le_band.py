import numpy as np, sys, scipy.sparse.linalg as spl
sys.path.insert(0,'/home/user/cheap'); import certify_v3 as C
D=np.load('/home/user/cheap/film4_feats.npz'); tw=np.load('/home/user/cheap/film4_twist.npy')
Hd=C.build(D['F'],list(D['keys']),D['pairs'],D['rms'],D['Cw'],D['imgs'],tw,None); H=Hd['H']; nle=2*Hd['ns']
E=Hd['Eps']; Es=E+E.T-__import__('scipy.sparse',fromlist=['diags']).diags(E.diagonal())
for sig in (1950.,2050.):
    w,V=spl.eigsh(H,k=40,sigma=sig,which='LM'); o=np.argsort(w); w,V=w[o],V[:,o]
    le=(V[:nle]**2).sum(0)
    for s in range(len(w)):
        if le[s]>0.5:
            x=np.abs(V[:,s]); b=x@(Es@x)
            print(f"sigma {sig}: lowest exciton-like state found {w[s]/1000:.3f} eV, LE weight {le[s]:.2f}, bound +/- {b:.0f} meV; states below it in window: {s}, lowest state in window {w[0]/1000:.3f}")
            break
