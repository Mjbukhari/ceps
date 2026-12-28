import sys,pickle,numpy as np; sys.path.insert(0,'/home/user/work/code')
from load import *
F=pickle.load(open('/home/user/work/code/feats.pkl','rb'))
TRAIN=sorted(k for k in blocks if k not in BLIND)
def oh(a,b):
    v=np.zeros(4); v[{(5,5):0,(5,4):1,(4,5):2,(4,4):3}[(a,b)]]=1; return v
# element spec: list of (row,col,featurefn) ; one model per "group" fitted on all rows of its members
def rows_J(k):
    f=F[k]; return [((0,2),np.r_[1,f['Jc'],f['Shh']*f['Sll'],f['Shl']*f['Slh']])]
def rows_LECT(k,which):
    f=F[k]; nA,nB=f['nA'],f['nB']
    d={'eA':((0,4),f['Sll']*oh(nA,nB)),'hA':((0,5),f['Shh']*oh(nA,nB)),
       'hB':((2,4),f['Shh']*oh(nB,nA)),'eB':((2,5),f['Sll']*oh(nB,nA))}
    return [d[which]]
def rows_CT(k,vq=True):
    f=F[k]; nA,nB=f['nA'],f['nB']
    r=[((4,4),np.r_[oh(nA,nB),f['Vhe_AB'],f['Vq_AB'] if vq else []]),((5,5),np.r_[oh(nB,nA),f['Vhe_BA'],f['Vq_BA'] if vq else []])]
    return r
def rows_CT_dist(k):
    f=F[k]; nA,nB=f['nA'],f['nB']
    return [((4,4),np.r_[oh(nA,nB),f['Vhe_AB']]),((5,5),np.r_[oh(nB,nA),f['Vhe_BA']])]
def rows_site(k):
    f=F[k]; nA,nB=f['nA'],f['nB']
    s2=f['Shh']**2+f['Sll']**2
    return [((0,0),np.r_[oh(nA,nB),s2,f['shA']]),((2,2),np.r_[oh(nB,nA),s2,f['shB']])]
def fit_predict(rowfn,train,test):
    X=[];y=[]
    for k in train:
        H=blocks[k]['H']*HA*1000
        for (ij,x) in rowfn(k): X.append(x); y.append(H[ij])
    X=np.array(X);y=np.array(y)
    w=np.linalg.lstsq(X,y,rcond=None)[0]
    out=[]
    for k in test:
        for (ij,x) in rowfn(k): out.append((k,ij,x@w))
    return out,w
def loo(rowfn):
    errs=[]
    for k in TRAIN:
        tr=[t for t in TRAIN if t!=k]
        pr,_=fit_predict(rowfn,tr,[k])
        H=blocks[k]['H']*HA*1000
        errs+= [p-H[ij] for (_,ij,p) in pr]
    return np.array(errs)
def blind(rowfn):
    pr,_=fit_predict(rowfn,TRAIN,BLIND)
    return np.array([p-blocks[k]['H'][ij]*HA*1000 for (k,ij,p) in pr])
