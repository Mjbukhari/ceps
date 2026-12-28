"""Assemble the CEPS LE/CT Hamiltonian of the Y6 film (or a cut of it) and its first-order certificate."""
import os as _os; _HERE=_os.path.dirname(_os.path.abspath(__file__))
import numpy as np, json, sys, time
from scipy.special import erf
from scipy.spatial.distance import cdist
import scipy.sparse as sp, scipy.sparse.linalg as spl
from . import place as PL
H2MEV=27211.386; A2B=1/0.529177; ALPHA,BETA,OMEGA=0.19,0.46,0.10
EM=json.load(open(_os.path.join(_HERE,'element_models.json'))); SM=json.load(open(_os.path.join(_HERE,'site_model.json')))
RC=np.load(_os.path.join(_HERE,'ref_atom_charges.npz')); DQ=[RC['dq0'],RC['dq1']]; Q0,QH,QL=RC['q0'],RC['qh'],RC['ql']
TW=np.load(_os.path.join(_HERE,'twist_map.npy'))         # angle, gap end1, gap end2 (GFN2, rigid twist of relaxed mol 1)
G0=float(np.load(_os.path.join(_HERE,'twist_gap0.npy')))
KAPPA=[0.283/0.346, 0.349/0.346]                    # TDDFT S1/S2 change per GFN2 gap change (crystal mol 3 vs mol 1)
REF=np.load(_os.path.join(_HERE,'ref_mol_00001.npz'))
E_X=REF['E'][:2]*H2MEV; EH,EL=REF['mo_energy'][PL.H]*H2MEV, REF['mo_energy'][PL.H+1]*H2MEV
DGAP_RELAX=(1.058-0.975)*1000                        # GFN2 gap, relaxed minus X-ray mol 1 (meV)
E_REF=[E_X[k]+KAPPA[k]*DGAP_RELAX for k in (0,1)]
CT_OFFSET=54.0; EPS_CT=170.0; VEH_SCALE=1.0; DCH=np.load(_os.path.join(_HERE,'film4_dch.npy')); CT_RELAX=1.03*DGAP_RELAX; EPS_GAP=17.0; import json as _j, os as _o; OWN={int(k):v for k,v in (_j.load(open(_os.path.join(_HERE,'film_own_lam.json'))).items() if _o.path.exists(_os.path.join(_HERE,'film_own_lam.json')) else [])}; SITE_OFF=[-127.1,-265.1]; SITE_EPS=[214.6,101.5]; OWN_OFFSET=14.0; EPS_OWN=114.0; TD=set(); EPS_TD=dict(ct=25.0,lect=5.0,J=5.0,shift1=10.0,shift2=10.0,intra=10.0,ctct=10.0)                       # CT model offset and max held-out error (ct_model.py, 10 pairs)
def twist_gap(theta):   # GFN2 gap rise (meV) for one end twisted by theta (deg), from the map
    th=np.abs(theta); th=np.minimum(th,180-th)
    return 1000*(np.interp(th,TW[:,0],TW[:,1:].mean(1))-G0)
def build(F, keys, pairs, rms_pl, Cw, imgs, tw, sites=None):
    """F: pair features; pairs: rows (i, j, img, dmin, dcom); tw: (n,2) end-group twists (deg). Returns dict."""
    k={kk:i for i,kk in enumerate(keys)}
    if sites is None: sites=np.arange(len(Cw))
    idx={int(s):n for n,s in enumerate(sites)}
    use=[n for n in range(len(pairs)) if int(pairs[n,0]) in idx and int(pairs[n,1]) in idx]
    ns,npair=len(sites),len(use); nle=2*ns; dim=nle+2*npair
    # placed all-atom positions per site (for electrostatics / CT energies); images per pair
    XA={int(s):np.array([x for _,x in PL.place(Cw[int(s)])[0]]) for s in sites}
    # site monomer energies: relaxed reference + twist correction
    dg=np.array([twist_gap(tw[int(s),0])+twist_gap(tw[int(s),1]) for s in sites])   # meV of GFN2 gap
    Emono=np.array([[E_REF[kk]+KAPPA[kk]*dg[n] for kk in (0,1)] for n in range(ns)])
    Emono=Emono+np.array(SITE_OFF)[None,:]
    dsite=np.array([[SITE_EPS[kk] for kk in (0,1)] for n in range(ns)])   # film-calibrated site bar (10 film molecules, held-out max)
    rows,cols,vals=[],[],[]; erows,ecols,evals=[],[],[]; ecls=[]
    epair=[]; cur=[-1]
    def put(r,c,v,e,cl='other'):
        ecls.append(cl); epair.append(cur[0])
        rows.append(r); cols.append(c); vals.append(v)
        if r!=c: rows.append(c); cols.append(r); vals.append(v)
        erows.append(r); ecols.append(c); evals.append(e)
    shift=np.zeros((ns,2)); shift_e=np.zeros((ns,2)); intra=np.zeros(ns); intra_e=np.zeros(ns)
    ctE=[]
    for q,n in enumerate(use):
        i,j,im=int(pairs[n,0]),int(pairs[n,1]),int(pairs[n,2]); a,b=idx[i],idx[j]
        cur[0]=n; td=n in TD
        f=F[n]; xa=XA[i]; xb=XA[j]+imgs[im]; r=cdist(xa,xb)*A2B; Kb=1/r; Ks=ALPHA/r+BETA*erf(OMEGA*r)/r
        # neighbour shifts of LE energies (electrostatic), S2 with fitted const/slope
        for side,(s_,X1,X2,KK) in (('A',(a,xa,xb,Kb)),('B',(b,xb,xa,Kb.T))):
            es=[-(DQ[kk]@KK@Q0)*H2MEV for kk in (0,1)]
            shift[s_,0]+=es[0]; shift[s_,1]+=SM['S2_const']+SM['S2_slope']*es[1]
            shift_e[s_,0]+=(EPS_TD['shift1'] if td else 19.0+0.75*abs(es[0])); shift_e[s_,1]+=(EPS_TD['shift2'] if td else 59.8)
            intra[s_]+=EM['intra']['w'][0]; intra_e[s_]+=(EPS_TD['intra'] if td else EM['intra']['eps'])
        # LE-LE couplings (TrESP, used as is)
        for ka in (0,1):
            for kb in (0,1):
                cls='J11' if ka==kb==0 else 'Jother'
                put(2*a+ka,2*b+kb,f[k[f'J{ka}{kb}']],(EPS_TD['J'] if td else EM[cls]['eps']),'coupling J')
        # CT states
        cAB,cBA=nle+2*q,nle+2*q+1
        envAB=(QH@(Kb@Q0))*H2MEV - (QL@(Kb.T@Q0))*H2MEV    # hole on A in B's field, electron on B in A's field
        envBA=(QH@(Kb.T@Q0))*H2MEV - (QL@(Kb@Q0))*H2MEV
        vAB=VEH_SCALE*(QH@Ks@QL)*H2MEV; vBA=VEH_SCALE*(QH@Ks.T@QL)*H2MEV
        dLa,dLb=dg[a]*1.03,dg[b]*1.03                     # twist raises the LUMO (CAM gap change ~ GFN2)
        eAB=(EL+dLb)-EH+envAB-vAB+CT_OFFSET+CT_RELAX+DCH[n,0]; eBA=(EL+dLa)-EH+envBA-vBA+CT_OFFSET+CT_RELAX+DCH[n,1]
        epsAB=globals()['EPS_CT']+EPS_GAP+0.3*abs(dLb); epsBA=globals()['EPS_CT']+EPS_GAP+0.3*abs(dLa)
        if n in OWN:
            eAB=OWN[n][0]+dLb+OWN_OFFSET+CT_RELAX; eBA=OWN[n][1]+dLa+OWN_OFFSET+CT_RELAX; epsAB=EPS_OWN+EPS_GAP+0.3*abs(dLb); epsBA=EPS_OWN+EPS_GAP+0.3*abs(dLa)
        if td: epsAB=epsBA=EPS_TD['ct']
        put(cAB,cAB,eAB,epsAB,'CT energy'); put(cBA,cBA,eBA,epsBA,'CT energy'); put(cAB,cBA,EM['CTCT']['w'][0],(EPS_TD['ctct'] if td else EM['CTCT']['eps']),'CT-CT'); ctE+= [eAB,eBA]
        # LE-CT couplings: electron transfer (CT keeps the hole on that molecule) or hole transfer
        for kk in (0,1):
            put(2*a+kk,cAB,EM[f'LECT_e{kk}']['w'][0]*f[k[f'e_A{kk}']],(EPS_TD['lect'] if td else EM[f'LECT_e{kk}']['eps']),'LE-CT')
            put(2*a+kk,cBA,EM[f'LECT_h{kk}']['w'][0]*f[k[f'h_A{kk}']],(EPS_TD['lect'] if td else EM[f'LECT_h{kk}']['eps']),'LE-CT')
            put(2*b+kk,cAB,EM[f'LECT_h{kk}']['w'][0]*f[k[f'h_B{kk}']],(EPS_TD['lect'] if td else EM[f'LECT_h{kk}']['eps']),'LE-CT')
            put(2*b+kk,cBA,EM[f'LECT_e{kk}']['w'][0]*f[k[f'e_B{kk}']],(EPS_TD['lect'] if td else EM[f'LECT_e{kk}']['eps']),'LE-CT')
    cur[0]=-1
    for s_ in range(ns):
        for kk in (0,1): put(2*s_+kk,2*s_+kk,Emono[s_,kk]+shift[s_,kk],shift_e[s_,kk],'neighbour shift'); erows.append(2*s_+kk); ecols.append(2*s_+kk); evals.append(dsite[s_,kk]); ecls.append('site energy'); epair.append(-1)
        put(2*s_,2*s_+1,intra[s_],intra_e[s_],'S1-S2 mixing')
    H=sp.csr_matrix((vals,(rows,cols)),shape=(dim,dim))
    Eps=sp.csr_matrix((evals,(erows,ecols)),shape=(dim,dim))   # upper triangle + diagonal
    return dict(epair=np.array(epair),ecls=np.array(ecls),Erc=(np.array(erows),np.array(ecols),np.array(evals)),H=H,Eps=Eps,ns=ns,npair=npair,dim=dim,Emono=Emono,shift=shift,ctE=np.array(ctE))
def certificate(Hd, nstates=3):
    w,V=spl.eigsh(Hd['H'],k=nstates,sigma=float(Hd['H'].diagonal().min())-200,which='LM')
    o=np.argsort(w); w,V=w[o],V[:,o]
    E=Hd['Eps'].tocoo(); fac=np.where(E.row==E.col,1.0,2.0)
    bound=np.array([np.sum(fac*E.data*np.abs(V[E.row,s])*np.abs(V[E.col,s])) for s in range(nstates)])
    nle=2*Hd['ns']; ctw=np.array([np.sum(V[nle:,s]**2) for s in range(nstates)])
    pr=np.array([1/np.sum(V[:nle,s]**4/np.sum(V[:nle,s]**2)**2) for s in range(nstates)])
    return dict(E=w,bound=bound,ct_weight=ctw,n_molecules_shared=pr/2)
