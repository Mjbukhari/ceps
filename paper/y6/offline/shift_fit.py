from load import *
import pickle; C=pickle.load(open('class.pkl','rb')); pc=C['pair_class']
from y6ceps.model import certify_v8 as CV
from scipy.spatial.distance import cdist
G=np.load('gfn2_film4.npz'); QG=G['charges']
d=json.load(open('inputs/film_mols.json'))
HD0=FM.build(FILM,{},{},S); rows,_=FM.model_check(HD0,MONO,BLOCKS,P,S)
R=[r for r in rows if r['element']=='neighbour shift' and BL[r['pair']]['cap'][r['rows'][0]]>=0.95]
out=[]
for r in R:
    n=r['pair']; i,j,im=int(P[n,0]),int(P[n,1]),int(P[n,2]); a=r['rows'][0]; t=a%2
    me,ot=(i,j) if a<2 else (j,i)
    Xme=np.array(d['xyz'][str(me)]); Xot=np.array(d['xyz'][str(ot)])
    sh=FILM['imgs'][im]; 
    if a<2: Xot=Xot+sh
    else: Xme=Xme+sh
    XA=np.array([x for _,x in CV.PL.place(FILM['Cw'][me])[0]])   # placed ref coords (for DQ order)
    K=1/(cdist(XA,Xot)*CV.A2B)
    es_ref=-(CV.DQ[t]@(1/(cdist(XA,np.array([x for _,x in CV.PL.place(FILM['Cw'][ot])[0]])+ (0 if a>=2 else sh))*CV.A2B))@CV.Q0)*CV.H2MEV
    es_g=-(CV.DQ[t]@K@QG[ot])*CV.H2MEV
    out.append((r['measured'],r['model'],es_ref,es_g,t,pc[n]))
o=np.array(out)
for t in (0,1):
  for c in (0,1):
    m=(o[:,4]==t)&(o[:,5]==c)
    if m.sum()<4: continue
    for k,name in ((1,'model'),(3,'GFN2 neighbour charges')):
        A=np.c_[np.ones(m.sum()),o[m,k]]; co=np.linalg.lstsq(A,o[m,0],rcond=None)[0]
        res=[]; idx=np.where(m)[0]
        for q in range(len(idx)):
            mm=np.ones(len(idx),bool); mm[q]=False; cc=np.linalg.lstsq(A[mm],o[idx[mm],0],rcond=None)[0]; res.append(o[idx[q],0]-A[q]@cc)
        res=np.array(res); print('S%d class %d n %d %-24s corr %.2f LOO rms %.0f max %.0f slope %.2f'%(t+1,c,m.sum(),name,np.corrcoef(o[m,0],o[m,k])[0,1],np.sqrt((res**2).mean()),np.abs(res).max(),co[1]))
