from load import *
import pickle; C=pickle.load(open('class.pkl','rb')); pc=C['pair_class']
G=np.load('gfn2_film4.npz'); O=G['orb']; eH=O[:,2]-np.nanmean(O[:,2]); eL=O[:,3]-np.nanmean(O[:,3]); eL1=O[:,4]-np.nanmean(O[:,4])
HD0=FM.build(FILM,{},{},S); rows,_=FM.model_check(HD0,MONO,BLOCKS,P,S)
R=[r for r in rows if r['element']=='CT energy' and BL[r['pair']]['cap'][r['rows'][0]]>=0.9]
y=np.array([r['measured'] for r in R]); mod=np.array([r['model'] for r in R])
hole=np.array([int(P[r['pair'],0]) if r['rows'][0]==4 else int(P[r['pair'],1]) for r in R]); el=np.array([int(P[r['pair'],1]) if r['rows'][0]==4 else int(P[r['pair'],0]) for r in R])
cls=np.array([pc[r['pair']] for r in R]); dmin=np.array([P[r['pair'],3] for r in R])
# measured site S1 of the molecules (TDDFT) as extra descriptor of how 'odd' the molecule is
def loo(X,y):
    n=len(y); res=np.zeros(n)
    for i in range(n):
        m=np.arange(n)!=i; co=np.linalg.lstsq(X[m],y[m],rcond=None)[0]; res[i]=y[i]-X[i]@co
    return res
print('n',len(y),'raw model err rms %.0f max %.0f mean %.0f'%(np.sqrt(np.mean((y-mod)**2)),np.abs(y-mod).max(),(y-mod).mean()))
F={'1':np.ones(len(y)),'model':mod,'dL_e':eL[el],'dH_h':eH[hole],'dL1_e':eL1[el],'gapterm':eL[el]-eH[hole],'dmin':dmin}
for names in (['1','model'],['1','model','gapterm'],['1','model','dL_e','dH_h'],['1','model','dL_e','dH_h','dL1_e'],['1','model','dL_e','dH_h','dmin']):
    X=np.c_[[F[k] for k in names]].T; r=loo(X,y)
    print('%-35s LOO rms %.0f max %.0f | flat-pairs max %.0f'%('+'.join(names),np.sqrt((r**2).mean()),np.abs(r).max(),np.abs(r[cls==0]).max() if (cls==0).any() else 0))
co=np.linalg.lstsq(np.c_[F['1'],F['model'],F['dL_e'],F['dH_h']],y,rcond=None)[0]; print('coef',co.round(2))
