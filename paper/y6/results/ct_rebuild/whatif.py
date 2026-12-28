import numpy as np, sys, json
sys.path.insert(0,'/home/user/cheap'); import certify; from certify import build, certificate
D=np.load('/home/user/cheap/film4_feats.npz'); tw=np.load('/home/user/cheap/film4_twist.npy')
certify.EPS_CT=float(sys.argv[1])
Hd=build(D['F'],list(D['keys']),D['pairs'],D['rms'],D['Cw'],D['imgs'],tw,None); c=certificate(Hd,3)
for s in range(3): print(f"EPS_CT {sys.argv[1]}: state {s+1} {c['E'][s]/1000:.3f} eV  bound +/- {c['bound'][s]:.0f}  CT weight {c['ct_weight'][s]:.2f}")
