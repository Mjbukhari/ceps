import sys, json, os, numpy as np, scipy.sparse as sp
sys.path.insert(0,'/home/user/y6off')
import settings as S
from y6ceps import film as FM
D=np.load('/home/user/y6off/y6ceps/model/film4_feats.npz',allow_pickle=True)
FILM=dict(F=D['F'],keys=D['keys'],pairs=D['pairs'],Cw=D['Cw'],imgs=D['imgs'],tw=np.load('/home/user/y6off/y6ceps/model/film4_twist.npy'))
MC=json.load(open('/mnt/project-files/y6-results/unity_extract/film_pair_blocks_mc.json'))
MM=json.load(open('/mnt/project-files/y6-results/unity_extract/film_monomers_full.json'))
caps={'CT energy':662.,'neighbour shift':198.,'coupling J':62.,'LE-CT':145.,'S1-S2 mixing':72.,'CT-CT':4.,'site energy':527.}
WANT=("LE_A1","LE_A2","LE_B1","LE_B2","CT_AB_1","CT_BA_1")
NUM=1.0; S.EPS_MEAS["site"]=NUM
def fold(v,lam,half):
    F=np.array(v['full_block']); lab=v['full_labels']
    P=[lab.index(x) for x in WANT if x in lab]; Q=[q for q in range(len(lab)) if q not in P]
    Hpp,Hpq,Hqq=F[np.ix_(P,P)],F[np.ix_(P,Q)],F[np.ix_(Q,Q)]
    q=np.linalg.eigvalsh(Hqq).min(); nV2=np.linalg.norm(Hpq,2)**2
    He=Hpp-Hpq@np.linalg.solve(Hqq-lam*np.eye(len(Q)),Hpq.T); He=0.5*(He+He.T)
    slope=nV2*half/((q-lam-half)*(q-lam)) if q-lam-half>0 else 1e9
    H6=np.full((6,6),np.nan); idx=[WANT.index(lab[p]) for p in P]; H6[np.ix_(idx,idx)]=He
    a,b=v['mol_a'],v['mol_b']; sg=np.array(MM[str(a)]['sign']+MM[str(b)]['sign']+[1,1],float)
    return H6*np.outer(sg,sg),slope
def blocks_at(lam,half):
    return {int(k):dict(H=fold(v,lam,half)[0],cap=v['cap'],ct_present=v['ct_present'],eps=NUM+fold(v,lam,half)[1]) for k,v in MC.items()}
mono={int(m):dict(E=v['E_meV'][:2]) for m,v in MM.items()}
def build(lam=1494.9,half=39.6):
    return FM.build(FILM,mono,blocks_at(lam,half),S)
if __name__=='__main__':
    Hd=build(); out,V=FM.certify_dominant_tail(Hd,3,caps,1e-3,measured_site_mols=list(mono))
    for o in out: print(o['state'],round(o['E_meV'],1),round(o['window_meV'],1),round(o['first_order_meV'],1),o['top_molecule'],o['n_dominant_unmeasured'])
    np.save('V3.npy',V)
    import pickle; pickle.dump({k:Hd[k] for k in ['H','er','ec','ev','ecl','meas','nle','ep']},open('Hd.pkl','wb'))
