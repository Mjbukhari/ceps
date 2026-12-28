import numpy as np, sys, json
sys.path.insert(0,'/home/user/cheap'); import certify_v5 as C, place as PL
D=np.load('film4_feats.npz'); tw=np.load('film4_twist.npy'); P=D['pairs']
TD={'f4268':(920,921,[1.729,1.745,1.989,2.049,2.064,2.101,2.312,2.339,2.372,2.385],[0.03,0.29,0.12,1.35,0.08,0.08,0.83,0.02,0.23,0.11]),
    'f5022':(1096,1097,[1.672,1.886,1.972,2.046,2.054,2.292,2.314,2.341,2.349,2.375],[0.09,0.25,0.04,1.95,0.01,0.16,0.38,0.03,0.07,0.02])}
MONO={920:(2.113,2.310),921:(1.981,2.263),1096:(2.050,2.306),1097:(2.005,2.277)}
for name,(a,b,E,f) in TD.items():
    for label,use_true in (('model site energies',False),('true monomer energies',True)):
        Hd=C.build(D['F'],list(D['keys']),P,D['rms'],D['Cw'],D['imgs'],tw,np.array([a,b]))
        H=Hd['H'].toarray()
        if use_true:
            for s_,m in enumerate((a,b)):
                for k in (0,1): H[2*s_+k,2*s_+k]+=MONO[m][k]*1000-Hd['Emono'][s_,k]
        r,c,e=Hd['Erc']; n=H.shape[0]; Em=np.zeros((n,n)); Em[r,c]=e; Em=Em+Em.T-np.diag(np.diag(Em))
        if use_true:
            for s_ in range(2):
                for k in (0,1): Em[2*s_+k,2*s_+k]=0.0+Em[2*s_+k,2*s_+k]-Hd['Erc'][2][(r==2*s_+k)&(c==2*s_+k)&(Hd['ecls']=='site energy')].sum()
        w,V=np.linalg.eigh(H); fac=np.where(np.eye(n)>0,1.0,1.0)
        B=[np.abs(V[:,s])@Em@np.abs(V[:,s]) for s in range(n)]; ctw=[(V[4:,s]**2).sum() for s in range(n)]
        print(f"{name} ({a}+{b}), {label}: CT diag {np.round(np.diag(H)[4:]).astype(int).tolist()}, LE diag {np.round(np.diag(H)[:4]).astype(int).tolist()}")
        for s in range(n):
            t=E[s]*1000; inside=abs(t-w[s])<=B[s]
            print(f"   state {s+1}: model {w[s]/1000:.3f} ± {B[s]/1000:.3f} eV (CT {ctw[s]:.2f})   TDDFT {E[s]:.3f} eV (f {f[s]:.2f})   diff {(t-w[s]):+.0f} meV  {'inside' if inside else 'OUTSIDE'}")
# site energy model vs monomer TDDFT
Hd=C.build(D['F'],list(D['keys']),P,D['rms'],D['Cw'],D['imgs'],tw,np.array([920,921,1096,1097]))
for s_,m in enumerate((920,921,1096,1097)):
    print(f"molecule {m}: model S1 {Hd['Emono'][s_,0]/1000:.3f} S2 {Hd['Emono'][s_,1]/1000:.3f}; TDDFT S1 {MONO[m][0]:.3f} S2 {MONO[m][1]:.3f}")
