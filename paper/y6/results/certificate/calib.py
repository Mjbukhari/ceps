import json, glob, numpy as np, sys
from pyscf import gto
from scipy.special import erf
from scipy.spatial.distance import cdist
sys.path.insert(0,'/home/user/cheap'); import place as PL; from mapping import map_to_ref
H2MEV=27211.386; A2B=1/0.529177; ALPHA,BETA,OMEGA=0.19,0.46,0.10
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json')); MI=P['molecule_info']
base=lambda m:int(MI[str(m)].get('same_as',m))
ref=np.load('/home/user/cheap/ref_mol1.npz'); S0=list(ref['heavy_sym']); X0=ref['heavy_xyz']; Q=[ref['q1'],ref['q2']]
# reference per-atom quantities (all 85 atoms, ref order) for CT energies
def ref_props():
    mol=gto.M(atom=PL.REF_ATOMS,basis='6-31g',verbose=0); S=mol.intor('int1e_ovlp'); lab=np.array([a for a,*_ in mol.ao_labels(fmt=False)])
    pop=lambda c: np.bincount(lab,c*(S@c),mol.natm)
    import ct_model_q  # ground-state ESP charges of mol 1
    return dict(h=pop(PL.C0[:,PL.H]),l=pop(PL.C0[:,PL.H+1]),q0=ct_model_q.q0)
def heavy(m):
    a=P['molecules'][str(m)]; return [s for s,_ in a if s!='H'], np.array([x for s,x in a if s!='H'])
def placed(m):
    S,X=heavy(m); r,p=map_to_ref(S0,X0,S,X); atoms,C,rms,det=PL.place(X[p]); return atoms,C,rms,det,X[p]
def mono_signs(m,atoms_pl,C_pl,det):
    d=np.load(f'/mnt/project-files/y6-results/mono/mol_0000{m}.npz'); at=json.loads(str(d['atoms']))
    ma=gto.M(atom=[(s,tuple(x)) for s,x in at],basis='6-31g',verbose=0); mp=gto.M(atom=atoms_pl,basis='6-31g',verbose=0)
    Sx=gto.intor_cross('int1e_ovlp',ma,mp); Ca=d['C']; h=PL.H
    sH=np.sign(Ca[:,h]@Sx@C_pl[:,h]); sL=np.sign(Ca[:,h+1]@Sx@C_pl[:,h+1])
    ov=[abs(Ca[:,h]@Sx@C_pl[:,h]),abs(Ca[:,h+1]@Sx@C_pl[:,h+1])]
    o=d['occ']; sLE=[]
    for k in range(2):
        Ta=Ca[:,o]@d['X'][k].astype(float)@Ca[:,~o].T; Tp=C_pl[:,PL.OCC]@PL.X0[k]@C_pl[:,~PL.OCC].T
        sLE.append(np.sign(np.sum(Ta*(Sx@Tp@Sx.T))))
    return dict(sH=sH,sL=sL,sLE=sLE,ov=ov)
def pair_feats(atA,CA,atB,CB,XhA,XhB):
    mA=gto.M(atom=atA,basis='6-31g',verbose=0); mB=gto.M(atom=atB,basis='6-31g',verbose=0)
    S=gto.intor_cross('int1e_ovlp',mA,mB); h=PL.H; o=PL.OCC
    f={}
    f['S_hh']=CA[:,h]@S@CB[:,h]; f['S_ll']=CA[:,h+1]@S@CB[:,h+1]
    CoA,CvA,CoB,CvB=CA[:,o],CA[:,~o],CB[:,o],CB[:,~o]
    for s in range(2):
        Xs=PL.X0[s]
        f[f'e_A{s}']=Xs[h,:]@(CvA.T@S@CB[:,h+1]); f[f'h_A{s}']=Xs[:,0]@(CoA.T@S@CB[:,h])
        f[f'e_B{s}']=Xs[h,:]@(CvB.T@S.T@CA[:,h+1]); f[f'h_B{s}']=Xs[:,0]@(CoB.T@S.T@CA[:,h])
    Di=1/(cdist(XhA,XhB)*A2B)
    for a in range(2):
        for b in range(2): f[f'J{a}{b}']=Q[a]@Di@Q[b]*H2MEV
    return f
if __name__=='__main__':
    blk=json.load(open('/mnt/project-files/y6-results/diab/diab_blocks.json'))
    pl={m:placed(m) for m in list(range(1,5))+list(range(11,21))}
    sg={}
    for m in range(1,5):
        sg[m]=mono_signs(m,pl[m][0],pl[m][1],pl[m][3]); print('mol',m,'placement rms %.2f det %+.0f'%(pl[m][2],pl[m][3]),'HOMO/LUMO overlap with placed ref',np.round(sg[m]['ov'],3),'signs',sg[m]['sH'],sg[m]['sL'],sg[m]['sLE'])
    names=['LE_A1','LE_A2','LE_B1','LE_B2','CT_A->B','CT_B->A']
    out={}
    for c in sorted(blk):
        pr=P['pairs'][c]; A,B=pr['mol_a'],pr['mol_b']; a,b=base(A),base(B)
        # translated partner: same signs as its base (translation keeps phases)
        phi={'LE_A1':sg[a]['sLE'][0],'LE_A2':sg[a]['sLE'][1],'LE_B1':sg[b]['sLE'][0],'LE_B2':sg[b]['sLE'][1],
             'CT_A->B':sg[a]['sH']*sg[b]['sL'],'CT_B->A':sg[b]['sH']*sg[a]['sL']}
        Hm=np.array(blk[c]['H']); kept=blk[c]['kept']
        Hal={(r,s):Hm[i,j]*phi[r]*phi[s] for i,r in enumerate(kept) for j,s in enumerate(kept)}
        f=pair_feats(pl[A][0],pl[A][1],pl[B][0],pl[B][1],pl[A][4],pl[B][4])
        out[c]=dict(H={f'{r}|{s}':v for (r,s),v in Hal.items()},f={k:float(v) for k,v in f.items()},bases=[a,b])
    json.dump(out,open('/home/user/cheap/calib.json','w'),indent=1)
    for c,v in out.items():
        print(c,'J11 TrESP %.1f TDDFT %.1f'%(v['f']['J00'],v['H'].get('LE_A1|LE_B1',np.nan)),' S_hh %.4f S_ll %.4f'%(v['f']['S_hh'],v['f']['S_ll']))
