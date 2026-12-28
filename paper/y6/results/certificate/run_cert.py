import numpy as np, sys, time, json
sys.path.insert(0,'/home/user/cheap'); from certify import build, certificate
D=np.load('/home/user/cheap/film4_feats.npz'); F=D['F']; keys=list(D['keys']); pairs=D['pairs']; Cw=D['Cw']; imgs=D['imgs']
tw=np.load('/home/user/cheap/film4_twist.npy')
mode=sys.argv[1]
if mode=='cut':
    com=Cw.mean(1); c=com.mean(0); d=np.linalg.norm(com-c,axis=1); sites=np.argsort(d)[:int(sys.argv[2])]
else:
    sites=None
t=time.time(); Hd=build(F,keys,pairs,D['rms'],Cw,imgs,tw,sites); tb=time.time()-t
cert=certificate(Hd,3)
print(f"{mode}: {Hd['ns']} molecules, {Hd['npair']} pairs, {Hd['dim']} states in the LE/CT space (built in {tb:.0f} s)")
print(' site energies (S1, meV): mean %.0f, spread %.0f; neighbour shift mean %.0f, spread %.0f'%(Hd['Emono'][:,0].mean(),Hd['Emono'][:,0].std(),Hd['shift'][:,0].mean(),Hd['shift'][:,0].std()))
print(' CT energies (meV): min %.0f, 1%% %.0f, median %.0f'%(Hd['ctE'].min(),np.percentile(Hd['ctE'],1),np.median(Hd['ctE'])))
for s in range(3): print(f"  state {s+1}: {cert['E'][s]/1000:.3f} eV  bound +/- {cert['bound'][s]:.0f} meV  CT weight {cert['ct_weight'][s]:.2f}  spread over ~{cert['n_molecules_shared'][s]:.1f} molecules")
json.dump({k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in cert.items()},open(f'/home/user/cheap/cert_{mode}.json','w'))
