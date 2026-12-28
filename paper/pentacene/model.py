import pickle,numpy as np
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']; G=pickle.load(open('gauge.pkl','rb'))
J=G['Jg']; n=len(J)
def X(kind='paper',act=False):
    jc=np.array([f['Jc_act' if act else 'Jc'] for f in D])
    if kind=='jc': return np.c_[jc]
    return np.c_[np.ones(n),jc,[f['S_hh']*f['S_ll'] for f in D],[f['S_hl']*f['S_lh'] for f in D]]
def loo(Xm,tr):
    e=[]
    for q in tr:
        r=[x for x in tr if x!=q]; w=np.linalg.lstsq(Xm[r],J[r],rcond=None)[0]; e.append(Xm[q]@w-J[q])
    return np.array(e)
rng=np.random.default_rng(0)
for kind,act in (('jc',False),('paper',False),('paper',True)):
    Xm=X(kind,act)
    for ntr in (12,24,48,96):
        stats=[]
        for rep in range(200):
            tr=list(rng.choice(n,ntr,replace=False)); te=np.setdiff1d(np.arange(n),tr)
            w=np.linalg.lstsq(Xm[tr],J[tr],rcond=None)[0]; e=Xm[te]@w-J[te]; l=loo(Xm,tr)
            eps=np.abs(l).max(); stats.append((np.abs(l).mean(),eps,np.abs(e).mean(),np.abs(e).max(),np.mean(np.abs(e)<=eps)))
        s=np.array(stats); print(kind,'act' if act else 'rigid',ntr,'LOO MAE %.2f eps(med) %.2f | test MAE %.2f max %.1f | inside eps median %.3f min %.3f'%(np.median(s[:,0]),np.median(s[:,1]),np.median(s[:,2]),np.median(s[:,3]),np.median(s[:,4]),s[:,4].min()))
