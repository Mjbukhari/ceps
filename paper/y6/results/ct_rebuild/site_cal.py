import numpy as np, sys, glob, json
sys.path.insert(0,'/home/user/cheap'); import certify_v5 as C
D=np.load('film4_feats.npz'); tw=np.load('film4_twist.npy'); P=D['pairs']
T={920:(2.113,2.310),921:(1.981,2.263),1096:(2.050,2.306),1097:(2.005,2.277)}
for f in glob.glob('/mnt/user-data/uploads/*mol_0[1-9]*.npz'):
    m=int(f.split('mol_')[-1][:5]); d=np.load(f)
    if m>=100: T[m]=tuple(d['E'][:2]*27.2114)
ms=sorted(T); Hd=C.build(D['F'],list(D['keys']),P,D['rms'],D['Cw'],D['imgs'],tw,np.array(ms))
mod=Hd['Emono']/1000; tru=np.array([T[m] for m in ms]); dif=(tru-mod)*1000
out={}
for k in (0,1):
    d=dif[:,k]; ho=np.array([d[i]-np.mean(np.delete(d,i)) for i in range(len(d))])
    out[k]=dict(offset=float(d.mean()),sd=float(d.std()),heldout_rms=float(np.sqrt(np.mean(ho**2))),heldout_max=float(np.abs(ho).max()))
    print(f"S{k+1}: TDDFT - model per molecule {np.round(d).astype(int).tolist()}; offset {d.mean():.0f}, spread {d.std():.0f}; after offset, held-out rms {out[k]['heldout_rms']:.0f}, max {out[k]['heldout_max']:.0f} meV")
print('molecules',ms); print('model S1',np.round(mod[:,0],3).tolist()); print('TDDFT S1',np.round(tru[:,0],3).tolist())
json.dump(out,open('site_cal.json','w'),indent=1)
