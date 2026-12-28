import sys;sys.path.insert(0,'/home/user/work/code')
from models import *
import functools
import exciton_pairs as ep
def generic(r,c):
    def fn(k):
        f=F[k]; nA,nB=f['nA'],f['nB']
        s2=f['Shh']**2+f['Sll']**2
        ex = lambda i: (nA,nB) if i in (0,1) else (nB,nA)
        if r==c and r<4: return [((r,c),np.r_[oh(*ex(r)),s2,f['shA'] if r<2 else f['shB']])]
        if r==c: return rows_CT(k)[r-4:r-3]
        if r<4 and c<4 and (r<2)==(c<2): return [((r,c),np.r_[oh(*ex(r))])]   # intramolecular
        if r<4 and c<4: return [((r,c),np.r_[1,f['Jc'],f['Shh']*f['Sll'],f['Shl']*f['Slh']])]
        if r<4 and c>=4:
            S = f['Sll'] if ((r<2)==(c==4)) else f['Shh']
            return [((r,c),S*oh(*ex(r)))]
        return [((r,c),np.r_[oh(nA,nB),f['Shh']*f['Sll'],f['Shl']*f['Slh']])]
    return fn
ELEM=[(r,c) for r in range(6) for c in range(r,6)]
W={e:fit_predict(generic(*e),TRAIN,[])[1] for e in ELEM}
def predict_block(k):
    B=np.zeros((6,6))
    for e in ELEM:
        (_,x),=generic(*e)(k); B[e]=B[e[::-1]]=x@W[e]
    return B/HA/1000
if __name__=='__main__':
    ref={n:dict(np.load(f'/tmp/zipdata/11/out/ref_mono_{n}rings.npz')) for n in (4,5)}
    monos={m:dict(e=ref[mols[m]['n_rings']]['e']) for m in range(len(mols))}
    pb={}
    for p in pairs:
        k=(p['i'],p['j']); pb[k]=dict(H=blocks[k]['H'] if k in blocks else predict_block(k))
    H,cti=ep.assemble(mols,range(len(mols)),pairs,monos,pb,2)
    w,V=np.linalg.eigh(H); print('dim',H.shape,'lowest',w[:5])
    nLE=200
    for s in range(3):
        v=V[:,s]; ct=(v[nLE:]**2).sum()
        wm=np.array([(v[2*m:2*m+2]**2).sum() for m in range(100)])
        for (a,b),idx in cti.items(): wm[a]+=v[idx]**2/2; wm[b]+=v[idx]**2/2
        print(s,'E %.3f CT %.2f PR %.1f'%(w[s],ct,1/(wm**2).sum()), 'top mols',np.argsort(-wm)[:6],[mols[m]['n_rings'] for m in np.argsort(-wm)[:6]])
