import numpy as np, sys, json, scipy.sparse.linalg as spl
sys.path.insert(0,'/home/user/cheap'); import certify as CF
D=np.load('/home/user/cheap/film4_feats.npz'); tw=np.load('/home/user/cheap/film4_twist.npy')
variant=sys.argv[1]
if variant=='clean':   # CT energies calibrated on cleanly captured CT states, with a scale on the e-h term
    CF.CT_OFFSET=42.518; CF.EPS_CT=74.0; CF.VEH_SCALE=1-0.19
Hd=CF.build(D['F'],list(D['keys']),D['pairs'],D['rms'],D['Cw'],D['imgs'],tw)
H=Hd['H']; nle=2*Hd['ns']
w,V=spl.eigsh(H,k=80,sigma=float(H.diagonal().min())-200,which='LM'); o=np.argsort(w); w,V=w[o],V[:,o]
E=Hd['Eps'].tocoo(); fac=np.where(E.row==E.col,1.0,2.0)
def bound(x): return float(np.sum(fac*E.data*np.abs(x[E.row])*np.abs(x[E.col])))
ctw=np.sum(V[nle:]**2,0)
# transition dipole proxy: LE S1 amplitudes summed with each site's S1 dipole direction (oscillator strength share)
print(f'{variant}: lowest 3 states', [(round(w[s]/1000,3),round(bound(V[:,s])),round(ctw[s],2)) for s in range(3)])
le=[s for s in range(len(w)) if ctw[s]<0.5]
if le: s=le[0]; print(f'  first exciton-like state (LE weight > 0.5): #{s+1} at {w[s]/1000:.3f} eV, bound +/- {bound(V[:,s]):.0f} meV, CT weight {ctw[s]:.2f}')
else: print('  no exciton-like state among the lowest 80; highest computed %.3f eV'%(w[-1]/1000))
print('  CT-like states below the first exciton-like state:',(ctw[:le[0]]>0.5).sum() if le else 'all 80')
r,c,e=Hd['Erc']; cls=Hd['ecls']; fac=np.where(r==c,1.0,2.0)
for s in ([0] + ([le[0]] if le and le[0]!=0 else [])):
    x=V[:,s]; tot=fac*e*np.abs(x[r])*np.abs(x[c])
    print(f'  bound of state #{s+1} by part:',{k:round(float(tot[cls==k].sum())) for k in sorted(set(cls))})
