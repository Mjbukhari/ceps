import numpy as np, sys
sys.path.insert(0,'/home/user/cheap'); import certify_v3 as C
C.EPS_CT=float(sys.argv[1]); D=np.load('/home/user/cheap/film4_feats.npz'); tw=np.load('/home/user/cheap/film4_twist.npy')
Hd=C.build(D['F'],list(D['keys']),D['pairs'],D['rms'],D['Cw'],D['imgs'],tw,None); c=C.certificate(Hd,3)
for s in range(3): print(f"v3 EPS_CT {sys.argv[1]}: state {s+1} {c['E'][s]/1000:.3f} eV bound +/- {c['bound'][s]:.0f}")
