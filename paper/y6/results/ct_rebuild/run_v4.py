import numpy as np, sys, json
sys.path.insert(0,'/home/user/cheap'); import certify_v4 as C
D=np.load('/home/user/cheap/film4_feats.npz'); tw=np.load('/home/user/cheap/film4_twist.npy')
if len(sys.argv)>1 and sys.argv[1]=='norelax': C.CT_RELAX=0.0
Hd=C.build(D['F'],list(D['keys']),D['pairs'],D['rms'],D['Cw'],D['imgs'],tw,None); c=C.certificate(Hd,6)
print('CT energies: min %.0f, 1%% %.0f, median %.0f; S1 site+shift median %.0f'%(Hd['ctE'].min(),np.percentile(Hd['ctE'],1),np.median(Hd['ctE']),np.median(Hd['Emono'][:,0]+Hd['shift'][:,0])))
for s in range(6): print(f"state {s+1}: {c['E'][s]/1000:.3f} eV  bound +/- {c['bound'][s]:.0f} meV  CT weight {c['ct_weight'][s]:.2f}  over ~{c['n_molecules_shared'][s]:.1f} molecules")
print({k:v for k,v in c.items() if k not in ('E','bound','ct_weight','n_molecules_shared')} if False else '')
json.dump({k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in c.items()},open('/home/user/cheap/cert_v4%s.json'%('_norelax' if len(sys.argv)>1 else ''),'w'))
