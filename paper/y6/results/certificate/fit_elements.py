import json, numpy as np
D=json.load(open('/home/user/cheap/calib.json'))
rows={}   # class -> list of (pair, feature vector, target)
def add(cls,c,x,y): rows.setdefault(cls,[]).append((c,np.atleast_1d(x).astype(float),float(y)))
for c,v in D.items():
    H,f=v['H'],v['f']
    for k in (0,1):
        for side,o in (('A','B'),('B','A')):
            le=f'LE_{side}{k+1}'
            for ct in ('CT_A->B','CT_B->A'):
                key=f'{le}|{ct}'
                if key not in H: continue
                # electron transfer when the CT keeps the hole on this molecule
                hole_here=(ct=='CT_A->B')==(side=='A')
                typ='e' if hole_here else 'h'
                add(f'LECT_{typ}{k}',c,f[f'{typ}_{side}{k}'],H[key])
        for l in (0,1):
            key=f'LE_A{k+1}|LE_B{l+1}'
            if key in H: add('J11' if k==l==0 else 'Jother',c,[f[f'J{k}{l}']],H[key])
    for side in 'AB':
        for k in (0,1):
            key=f'LE_{side}{k+1}|LE_{side}{k+1}'
            if key in H:
                mono=json.load(open('/home/user/cheap/mono_E.json'))[str(v['bases'][0 if side=='A' else 1])][k]
                add(f'site{k}',c,[1.0,f['S_hh']**2+f['S_ll']**2],H[key]-mono)
        key=f'LE_{side}1|LE_{side}2'
        if key in H: add('intra',c,[1.0],H[key])
    if 'CT_A->B|CT_B->A' in H: add('CTCT',c,[1.0],H['CT_A->B|CT_B->A'])
res={}
for cls,R in sorted(rows.items()):
    pairs=sorted(set(r[0] for r in R)); X=np.array([r[1] for r in R]); y=np.array([r[2] for r in R]); pc=[r[0] for r in R]
    fixed=cls.startswith('J')      # TrESP couplings used as is: prediction = feature
    if fixed:
        e=y-X[:,0]; w=np.array([1.0])
    else:
        w=np.linalg.lstsq(X,y,rcond=None)[0]; e=[]
        for k in range(len(y)):
            m=np.array([p!=pc[k] for p in pc])
            if m.sum()<X.shape[1]: e.append(np.nan); continue
            wk=np.linalg.lstsq(X[m],y[m],rcond=None)[0]; e.append(y[k]-X[k]@wk)
        e=np.array(e)
    eps=float(np.nanmax(np.abs(e))); rms=float(np.sqrt(np.nanmean(e**2)))
    res[cls]=dict(w=w.tolist(),eps=eps,rms=rms,n=len(y),npairs=len(pairs),sd_target=float(np.std(y)))
    print(f'{cls:8s} n={len(y):2d} ({len(pairs)} pairs)  target spread {np.std(y):6.1f}  held-out rms {rms:6.1f}  max {eps:6.1f} meV  weights {np.round(w,1)}')
json.dump(res,open('/home/user/cheap/element_models.json','w'),indent=1)
