import sys;sys.path.insert(0,'/home/user/work/code')
from film import *
# element error bars = max LOO error per element
EPS={}
for e in ELEM:
    err=[]
    for k in TRAIN:
        tr=[t for t in TRAIN if t!=k]
        pr,_=fit_predict(generic(*e),tr,[k]); err+=[abs(p-blocks[k]['H'][e]*HA*1000) for (_,_,p) in pr]
    EPS[e]=max(err)
ref={n:dict(np.load(f'/tmp/zipdata/11/out/ref_mono_{n}rings.npz')) for n in (4,5)}
monos={m:dict(e=ref[mols[m]['n_rings']]['e']) for m in range(len(mols))}
pb={(p['i'],p['j']):dict(H=blocks[(p['i'],p['j'])]['H'] if (p['i'],p['j']) in blocks else predict_block((p['i'],p['j']))) for p in pairs}
H,cti=ep.assemble(mols,range(len(mols)),pairs,monos,pb,2)
w,V=np.linalg.eigh(H); X=V[:,:3]
pred=[(p['i'],p['j']) for p in pairs if (p['i'],p['j']) not in blocks]
def contrib(k):
    i,j=k; g=[2*i,2*i+1,2*j,2*j+1,cti[(i,j)],cti[(j,i)]]
    c=np.zeros(3)
    for (r,cc),eps in EPS.items():
        fac=1 if r==cc else 2
        c+=fac*np.abs(X[g[r]])*np.abs(X[g[cc]])*eps
    return c
C={k:contrib(k) for k in pred}
tot=sum(C.values()); print('initial bound per state',tot,'max',tot.max(),'eps',{e:round(v,1) for e,v in EPS.items()})
def curve(order):
    rem=tot.copy(); out=[rem.max()]
    for k in order: rem=rem-C[k]; out.append(rem.max())
    return np.array(out)
eta={k:C[k].sum() for k in pred}
orders={'cert':sorted(pred,key=lambda k:-C[k].max()),'cert_sum':sorted(pred,key=lambda k:-eta[k]),
 'com':sorted(pred,key=lambda k:pidx[k]['dcom']),'atom':sorted(pred,key=lambda k:pidx[k]['dall'])}
for n,o in orders.items():
    c=curve(o); print(n,[round(c[i]) for i in (0,20,40,80)],'below100',int(np.argmax(c<100)),'below40',int(np.argmax(c<40)))
rng=np.random.default_rng(0); rc=np.mean([curve([pred[q] for q in rng.permutation(len(pred))]) for _ in range(50)],0)
print('random',[round(rc[i]) for i in (0,20,40,80)])
def n90(o):
    s=np.cumsum([eta[k] for k in o]); return int(np.argmax(s>=0.9*s[-1]))+1
print('n90 cert',n90(orders['cert_sum']),'atom',n90(orders['atom']),'com',n90(orders['com']))
print('top20 cert kinds',[ ''.join(sorted('PT'[mols[x]['n_rings']==4] for x in k)) for k in orders['cert_sum'][:20]].count('PP'))
R=np.array([curve([pred[q] for q in rng.permutation(len(pred))]) for _ in range(50)])
np.savez('/tmp/cert_blend.npz',cert=curve(orders['cert']),atom=curve(orders['atom']),com=curve(orders['com']),
  rmean=R.mean(0),rlo=np.percentile(R,10,0),rhi=np.percentile(R,90,0),E=w[:3],
  wm=np.array([[(V[2*m:2*m+2,s]**2).sum()+sum(V[idx,s]**2/2 for (a,b),idx in cti.items() if m in (a,b)) for m in range(100)] for s in range(3)]),
  top=np.array(orders['cert_sum'][:20]),topatom=np.array(orders['atom'][:20]))
print('saved')
