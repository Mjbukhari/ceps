import numpy as np, sys
from tblite.interface import Calculator
sys.path.insert(0,'/home/user/cheap'); import place as PL
from scipy.spatial.distance import cdist
num={'H':1,'C':6,'N':7,'O':8,'F':9,'S':16}; A2B=1/0.529177; NAO={'H':1,'C':4,'N':4,'O':4,'F':4,'S':9}
REFX=np.array([x for _,x in PL.REF_ATOMS]); REFS=[s for s,_ in PL.REF_ATOMS]
c=REFX.mean(0); u=np.linalg.svd(REFX-c)[2][0]; END1=((REFX-c)@u>0)          # atoms on end 1 (ref atom order)
def own_geom(heavy_xyz):
    atoms,C,rms,det=PL.place(heavy_xyz); sym=[a for a,_ in atoms]; X=np.array([x for _,x in atoms]); hv=np.array([a!='H' for a in sym])
    Xo=X.copy(); Xo[hv]=heavy_xyz; Hi=np.where(~hv)[0]; Hv=np.where(hv)[0]; nb=Hv[np.argmin(cdist(X[Hi],X[Hv]),1)]; Xo[Hi]=X[Hi]+(Xo[nb]-X[nb]); return sym,Xo
def end_model(sym,X):
    """GFN2 LUMO, LUMO+1: energies (meV) and end-1 fractions -> 2x2 end-basis (Delta=H11-H22, t=H12)."""
    calc=Calculator('GFN2-xTB',np.array([num[s] for s in sym]),X*A2B); calc.set('verbosity',0); calc.set('save-integrals',1); r=calc.singlepoint()
    e=r.get('orbital-energies')*27211.4; occ=r.get('orbital-occupations'); h=np.where(occ>1)[0][-1]
    Cm=r.get('orbital-coefficients'); S=r.get('overlap-matrix'); lab=np.repeat(np.arange(len(sym)),[NAO[s] for s in sym])
    assert len(lab)==Cm.shape[0], (len(lab),Cm.shape)
    if Cm.shape[1]!=Cm.shape[0]: pass
    out=[]
    for p in (h+1,h+2):
        cp=Cm[:,p]; pop=np.bincount(lab,cp*(S@cp),len(sym)); out.append(pop[END1].sum())
    fL,fL1=out; eL,eL1=e[h+1],e[h+2]
    th=np.arccos(np.sqrt(np.clip(fL,0,1)))   # |L>=cos th |e1> + sin th |e2> (sign of t not fixed by fractions)
    R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); Hm=R@np.diag([eL,eL1])@R.T
    return dict(fL=fL,fL1=fL1,split=eL1-eL,Delta=Hm[0,0]-Hm[1,1],t=abs(Hm[0,1]),gap=e[h+1]-e[h])
if __name__=='__main__':
    import json
    P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json'))
    import calib
    for m in (1,3):
        S_,X_=calib.heavy(m); r,p=calib.map_to_ref(calib.S0,calib.X0,S_,X_); sym,X=own_geom(X_[p]); print('crystal mol',m,{k:round(v,3) for k,v in end_model(sym,X).items()})
    D=np.load('/home/user/cheap/film4_feats.npz')
    for s in (1096,1097,920):
        sym,X=own_geom(D['Cw'][s]); print('film',s,{k:round(v,3) for k,v in end_model(sym,X).items()})
