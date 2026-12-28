import json, glob, numpy as np, sys
sys.path.insert(0,'/home/user/cheap'); from thole import polarization
exec(open('/home/user/cheap/ct_model.py').read().split("rows=[]")[0])   # Q (per-molecule charges), P, blk, base
rows=json.load(open('/home/user/cheap/ct_rows.json'))
out=[]
for r in rows:
    c=r['pair']; pr=P['pairs'][c]
    f=glob.glob(f'/mnt/project-files/y6-results/*/results/dimers/dimer_{c}.npz')[0]; at=json.loads(str(np.load(f)['atoms']))
    X=np.array([x for s,x in at]); sym=[s for s,x in at]; na=len(X)//2
    mA,mB=Q[base(pr['mol_a'])],Q[base(pr['mol_b'])]
    don,acc=(mA,mB) if r['ct']=='CT_A->B' else (mB,mA)
    qion=np.zeros(len(X))
    if r['ct']=='CT_A->B': qion[:na]=don['h']; qion[na:]=-acc['l']
    else: qion[na:]=don['h']; qion[:na]=-acc['l']
    isA=np.arange(len(X))<na
    # each ion's charge polarizes the OTHER molecule (intermolecular induction)
    qA=qion*isA; qB=qion*(~isA)
    p_inter=polarization(X,sym,qA,~isA)+polarization(X,sym,qB,isA)
    p_all=polarization(X,sym,qion,np.ones(len(X),bool))
    out.append(dict(r,p_inter=p_inter,p_all=p_all))
    print(f"{c} {r['ct']}: TDDFT {r['tddft']:5.0f}  model {r['gap']+r['env']-r['veh']:5.0f}  residual {r['tddft']-(r['gap']+r['env']-r['veh']):5.0f}  P_inter {p_inter:6.0f}  P_all {p_all:6.0f}  captured {r['cap']:.2f}",flush=True)
json.dump(out,open('/home/user/cheap/ct_rows_pol.json','w'),indent=1)
def loo(rows,pfeat,slope_fixed):
    y=np.array([r['tddft']-r['gap']-r['env']+r['veh'] for r in rows]); pc=[r['pair'] for r in rows]
    p=np.array([r[pfeat] for r in rows]) if pfeat else np.zeros(len(rows))
    e=[]
    for k in range(len(y)):
        m=np.array([q!=pc[k] for q in pc])
        if slope_fixed: e.append(y[k]-p[k]-np.mean(y[m]-p[m]))
        else:
            X=np.c_[np.ones(m.sum()),p[m]]; w=np.linalg.lstsq(X,y[m],rcond=None)[0]; e.append(y[k]-w[0]-w[1]*p[k])
    e=np.array(e); return np.sqrt(np.mean(e**2)),np.abs(e).max()
for name,sel in (('all CT states',out),('clean CT states (captured >= 0.7)',[r for r in out if r['cap']>=0.7])):
    print(name)
    print('  no polarization:          rms %.0f max %.0f'%loo(sel,None,True))
    for pf in ('p_inter','p_all'):
        print(f'  + {pf} (slope 1, no fit): rms %.0f max %.0f'%loo(sel,pf,True), f'| slope fitted: rms %.0f max %.0f'%loo(sel,pf,False))
