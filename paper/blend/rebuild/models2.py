"""Rebuilt Delta-models for the pentacene:tetracene blend (one script, reproducible).
Site energies: species/pair-type offsets + frontier overlap^2 + electrostatic shift + dispersion sum r^-6.
LE-CT couplings: state-specific overlaps weighted by each LE state's TDA amplitudes.
Other elements as in the original descriptor set."""
import sys; sys.path.insert(0,'/home/user/work/code')
import io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    from models import F, blocks, HA, TRAIN, BLIND, oh, fit_predict, rows_CT, rows_CT_dist
    from load import mols, pairs, pidx, kind
def generic2(r,c):
    def fn(k):
        f=F[k]; nA,nB=f['nA'],f['nB']
        s2=f['Shh']**2+f['Sll']**2
        ex=lambda i:(nA,nB) if i in (0,1) else (nB,nA)
        if r==c and r<4:
            return [((r,c),np.r_[oh(*ex(r)),s2,f['shA'] if r<2 else f['shB'],f['r6']])]
        if r==c: return rows_CT(k)[r-4:r-3]
        if r<4 and c<4 and (r<2)==(c<2): return [((r,c),np.r_[oh(*ex(r))])]
        if r<4 and c<4: return [((r,c),np.r_[1,f['Jc'],f['Shh']*f['Sll'],f['Shl']*f['Slh']])]
        if r<4 and c>=4:
            s=r%2
            if r<2: x=f['eA'][s] if c==4 else f['hA'][s]
            else:   x=f['hB'][s] if c==4 else f['eB'][s]
            return [((r,c),x*oh(*ex(r)))]
        return [((r,c),np.r_[oh(nA,nB),f['Shh']*f['Sll'],f['Shl']*f['Slh']])]
    return fn
ELEM=[(r,c) for r in range(6) for c in range(r,6)]
def cls(r,c):
    if r==c: return 'site' if r<4 else 'E_CT'
    if r<4 and c<4: return 'intra' if (r<2)==(c<2) else 'J'
    if r<4: return 'LE-CT'
    return 'CT-CT'
def predict_block(k,train=TRAIN):
    B=np.zeros((6,6))
    for e in ELEM:
        pr,_=fit_predict(generic2(*e),train,[k]); (_,_,p),=pr; B[e]=B[e[::-1]]=p
    return B/HA/1000
