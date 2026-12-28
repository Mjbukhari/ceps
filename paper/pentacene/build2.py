# descriptors for all pairs: J_TrESP (ref charges, actual atoms), J_cheap own, J_cheap rigid-ref charges (actual atoms)
import pickle,numpy as np
g=pickle.load(open('canon.pkl','rb')); t=pickle.load(open('truth.pkl','rb')); JT=pickle.load(open('jtresp.pkl','rb'))
L=g['L']; M=g['mols']; P=t['P']; qT=np.load('q_tresp.npy'); qr=np.load('mono/m000.npz')['qt']
Q={}; E={}
for m in range(1,801):
    d=np.load(f'mono/m{m:03d}.npz'); q=d['qt']; Q[m]=q*np.sign(q@qr); E[m]=float(d['e'])*27211.386
def Jq(a,b,qa,qb):
    xa=M[a]['xyz']; xb=M[b]['xyz']; d=xb.mean(0)-xa.mean(0); sh=-L*np.round(d/L)
    r=np.linalg.norm(xa[:,None]-xb[None]-sh,axis=-1)/0.52917721; return qa@(1/r)@qb*27211.386
F=dict(JT=np.array([Jq(a,b,qT,qT) for a,b in P]),Jown=np.array([Jq(a,b,Q[a],Q[b]) for a,b in P]),Jrig=np.array([Jq(a,b,qr,qr) for a,b in P]),Echeap=E)
F['dJ']=F['Jown']-F['Jrig']
pickle.dump(F,open('desc2.pkl','wb'))
y=JT['coul']; X=np.c_[F['JT'],F['dJ']]; w=np.linalg.lstsq(X,y,rcond=None)[0]; print('all-pair fit to Coulomb', w, 'MAE %.2f'%np.mean(np.abs(X@w-y)))
