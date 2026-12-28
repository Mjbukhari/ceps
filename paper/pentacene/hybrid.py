import pickle,numpy as np,os,sys
g=pickle.load(open('canon.pkl','rb')); t=pickle.load(open('truth.pkl','rb')); JT=pickle.load(open('jtresp.pkl','rb')); G=pickle.load(open('gauge.pkl','rb'))
L=g['L']; M=g['mols']; P=t['P']; coul=JT['coul']; qT=np.load('q_tresp.npy')
have={m for m in range(0,801) if os.path.exists(f'mono/m{m:03d}.npz')}
ref=np.load('mono/m000.npz'); qr=ref['qt']
# gauge of cheap charges per molecule: align sign with reference
Q={}
for m in have-{0}:
    q=np.load(f'mono/m{m:03d}.npz')['qt']; Q[m]=q*np.sign(q@qr)
kap=np.linalg.norm(qT)/np.linalg.norm(qr)
idx=[k for k,(a,b) in enumerate(P) if a in Q and b in Q]; print('pairs with both done',len(idx))
def Jq(a,b,qa,qb):
    xa=M[a]['xyz']; xb=M[b]['xyz']; d=xb.mean(0)-xa.mean(0); sh=-L*np.round(d/L)
    r=np.linalg.norm(xa[:,None]-xb[None]-sh,axis=-1)/0.52917721; return qa@(1/r)@qb*27211.386
y=coul[idx]
res={}
res['TrESP ref']=np.array([Jq(a,b,qT,qT) for a,b in (P[k] for k in idx)])
res['cheap own']=np.array([Jq(a,b,Q[a],Q[b]) for a,b in (P[k] for k in idx)])
res['cheap rigid']=np.array([Jq(a,b,qr,qr) for a,b in (P[k] for k in idx)])
res['hybrid']=np.array([Jq(a,b,qT+kap*(Q[a]-qr),qT+kap*(Q[b]-qr)) for a,b in (P[k] for k in idx)])
# per-atom ratio variant
for name,x in res.items():
    # sign of each pair's truth in Jc gauge may differ from own-charge gauge only via per molecule sign, which we aligned to ref -> consistent
    c=np.sum(y*x)/np.sum(x*x); print('%-12s scale %.3f MAE %.2f p95 %.2f max %.1f'%(name,c,np.mean(np.abs(y-c*x)),np.percentile(np.abs(y-c*x),95),np.max(np.abs(y-c*x))))
X=np.c_[res['TrESP ref'],res['cheap own']-res['cheap rigid']]; w=np.linalg.lstsq(X,y,rcond=None)[0]; print('combo w',w,'MAE %.2f'%np.mean(np.abs(X@w-y)))
