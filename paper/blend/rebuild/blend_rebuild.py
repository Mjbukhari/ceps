import sys; sys.path.insert(0,'/home/user/work/rebuild'); sys.path.insert(0,'/home/user/work/code')
import json,numpy as np
from models2 import *
import exciton_pairs as ep
out={}
# ---- element statistics
LOO={e:[] for e in ELEM}
for k in TRAIN:
    tr=[t for t in TRAIN if t!=k]
    for e in ELEM:
        pr,_=fit_predict(generic2(*e),tr,[k]); LOO[e]+=[p-blocks[k]['H'][e]*HA*1000 for (_,_,p) in pr]
EPS={e:float(np.max(np.abs(v))) for e,v in LOO.items()}
RMS={e:float(np.sqrt(np.mean(np.square(v)))) for e,v in LOO.items()}
BL={e:[] for e in ELEM}; inside=0; nbl=0; blk_err={}
for e in ELEM:
    pr,_=fit_predict(generic2(*e),TRAIN,BLIND)
    for (k,ij,p) in pr:
        d=p-blocks[k]['H'][e]*HA*1000; BL[e].append(d); nbl+=1; inside+=abs(d)<=EPS[e]; blk_err.setdefault(k,{})[e]=d
cl={}
for e in ELEM:
    c=cls(*e); cl.setdefault(c,dict(loo=[],bl=[],y=[]))
    cl[c]['loo']+=LOO[e]; cl[c]['bl']+=BL[e]; cl[c]['y']+=[blocks[k]['H'][e]*HA*1000 for k in TRAIN]
out['classes']={c:dict(loo_mae=float(np.mean(np.abs(v['loo']))),loo_max=float(np.max(np.abs(v['loo']))),blind_mae=float(np.mean(np.abs(v['bl']))),
     range=float(np.ptp(v['y'])),pct=float(100*np.mean(np.abs(v['loo']))/np.ptp(v['y']))) for c,v in cl.items()}
allbl=np.concatenate([BL[e] for e in ELEM]); out['blind_all_mae']=float(np.mean(np.abs(allbl))); out['blind_inside']=[int(inside),int(nbl)]
# strongly mixed blind pair: largest |LE-CT|
mix=max(BLIND,key=lambda k:max(abs(blocks[k]['H'][e])*HA*1000 for e in ELEM if cls(*e)=='LE-CT'))
out['mixed_pair']=dict(pair=list(mix),lect_range=[float(min(abs(blocks[mix]['H'][e])*HA*1000 for e in [(0,4),(0,5),(2,4),(2,5)])),float(max(abs(blocks[mix]['H'][e])*HA*1000 for e in ELEM if cls(*e)=='LE-CT'))],
   lect_maxerr=float(max(abs(blk_err[mix][e]) for e in ELEM if cls(*e)=='LE-CT')))
# CT model with distance only
errs=[]
for k in TRAIN:
    pr,_=fit_predict(rows_CT_dist,[t for t in TRAIN if t!=k],[k]); errs+=[p-blocks[k]['H'][ij]*HA*1000 for (_,ij,p) in pr]
out['ct_dist_loo']=float(np.mean(np.abs(errs)))
# ---- film Hamiltonian
ref={n:dict(np.load(f'/tmp/zipdata/11/out/ref_mono_{n}rings.npz')) for n in (4,5)}
monos={m:dict(e=ref[mols[m]['n_rings']]['e']) for m in range(len(mols))}
pb={}; pred=[]
for p in pairs:
    k=(p['i'],p['j'])
    if k in blocks: pb[k]=dict(H=blocks[k]['H'])
    else: pb[k]=dict(H=predict_block(k)); pred.append(k)
H,cti=ep.assemble(mols,range(len(mols)),pairs,monos,pb,2)
np.save('/home/user/work/rebuild/H_blend.npy',H); 
import pickle; pickle.dump(cti,open('/home/user/work/rebuild/cti.pkl','wb'))
w,V=np.linalg.eigh(H); nLE=200
st=[]
for s in range(3):
    v=V[:,s]; wm=np.array([(v[2*m:2*m+2]**2).sum() for m in range(100)])
    for (a,b),idx in cti.items(): wm[a]+=v[idx]**2/2; wm[b]+=v[idx]**2/2
    top=np.argsort(-wm)[:15]
    st.append(dict(E=float(w[s]),ct=float((v[nLE:]**2).sum()),pr=float(1/(wm**2).sum()),npen_top15=int(sum(mols[m]['n_rings']==5 for m in top))))
out['states']=st
# ---- certificate
X=V[:,:3]
def gidx(k):
    i,j=k; return [2*i,2*i+1,2*j,2*j+1,cti[(i,j)],cti[(j,i)]]
def contrib(k,scale):
    g=gidx(k); c=np.zeros(3)
    for (r,cc),eps in scale.items():
        fac=1 if r==cc else 2; c+=fac*np.abs(X[g[r]])*np.abs(X[g[cc]])*eps
    return c
def var(k):
    g=gidx(k); c=np.zeros(3)
    for (r,cc),s in RMS.items():
        fac=1 if r==cc else 2; c+=s**2*(fac*X[g[r]]*X[g[cc]])**2
    return c
C={k:contrib(k,EPS) for k in pred}; Vr={k:var(k) for k in pred}
tot=sum(C.values()); vtot=sum(Vr.values())
out['bound_states']=tot.tolist(); out['band95']=float(2*np.sqrt(vtot.max()))
eta={k:C[k].sum() for k in pred}
def curve(order):
    rem=tot.copy(); vr=vtot.copy(); o=[rem.max()]; b=[2*np.sqrt(vr.max())]
    for k in order: rem=rem-C[k]; vr=vr-Vr[k]; o.append(rem.max()); b.append(2*np.sqrt(max(vr.max(),0)))
    return np.array(o),np.array(b)
orders={'cert':sorted(pred,key=lambda k:-C[k].max()),'com':sorted(pred,key=lambda k:pidx[k]['dcom']),'atom':sorted(pred,key=lambda k:pidx[k]['dall'])}
res={}
for n,o in orders.items():
    c,b=curve(o); res[n]=dict(at=[float(c[i]) for i in (0,20,40,80)],band40=float(b[40]),
        cross={str(t):(int(np.argmax(c<t)) if (c<t).any() else None) for t in (100,60,40)},curve=c[:81].tolist())
rng=np.random.default_rng(0); R=[];RB=[]
for _ in range(50):
    c,b=curve([pred[q] for q in rng.permutation(len(pred))]); R.append(c); RB.append(b)
R=np.array(R); RB=np.array(RB)
res['random']=dict(at=[float(R.mean(0)[i]) for i in (0,20,40,80)],band40=float(RB.mean(0)[40]),curve=R.mean(0)[:81].tolist(),lo=np.percentile(R,10,0)[:81].tolist(),hi=np.percentile(R,90,0)[:81].tolist())
def nfrac(o,f):
    s=np.cumsum([eta[k] for k in o]); return int(np.argmax(s>=f*s[-1]))+1
eta_order=sorted(pred,key=lambda k:-eta[k])
res['n50']=dict(cert=nfrac(eta_order,0.5)); res['n90']=dict(cert=nfrac(eta_order,0.9),com=nfrac(orders['com'],0.9),atom=nfrac(orders['atom'],0.9))
res['top20_PP']=int(sum(kind(pidx[k])=='PP' for k in eta_order[:20]))
res['closest20']=dict(kinds={t:int(sum(kind(pidx[k])==t for k in sorted(pidx,key=lambda k:pidx[k]['dall'])[:20])) for t in ('PP','PT','TT')},
   dmin=float(min(pidx[k]['dall'] for k in pidx)),d20=float(sorted(pidx[k]['dall'] for k in pidx)[19]))
out['selection']=res; out['npred']=len(pred)
out['eps']={f'{r}{c}':v for (r,c),v in EPS.items()}
json.dump(out,open('/home/user/work/rebuild/blend_rebuild.json','w'),indent=1)
print(json.dumps({k:v for k,v in out.items() if k not in ('selection','eps')},indent=1))
print({n:(v['at'],v.get('cross'),round(v['band40'],2)) for n,v in res.items() if isinstance(v,dict) and 'at' in v})
print('n50',res['n50'],'n90',res['n90'],'top20PP',res['top20_PP'],'closest20',res['closest20'])
