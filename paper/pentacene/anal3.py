import pickle,numpy as np,os
from scipy.optimize import linear_sum_assignment
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb')); F=D['F']; qt=D['qt']; G=pickle.load(open('gauge.pkl','rb')); g=pickle.load(open('canon.pkl','rb'))
s=G['s']; P=t['P']; pr=t['parts']; coul=pr[:,1]
rows=[l.split('\t')[1] for l in open('/mnt/project-files/pentacene-data/EET_Data.txt')][1:]
dc=np.array([f['d_com'] for f in F]); jc=np.array([f['Jc'] for f in F])
B2A=0.52917721; H2M=27211.386
def rd(p):
    Ls=open(p).read().split('\n'); at=[l.split() for l in Ls if len(l.split())==4 and not l.startswith('#')]
    return np.array([x[0] for x in at]),np.array([[float(v) for v in x[1:]] for x in at])
sym0=g['sym']; y0=g['ref']
def match(sy,x):
    # match to reference by kabsch over 4 inertia flips
    c=x[sy=='C'].mean(0); w,V=np.linalg.eigh(np.cov((x[sy=='C']-c).T)); V=V[:,::-1]
    if np.linalg.det(V)<0: V[:,2]*=-1
    best=None
    for f in ([1,1,1],[-1,-1,1],[-1,1,-1],[1,-1,-1]):
        yy=(x-c)@(V*np.array(f)); perm=np.zeros(len(sy),int)
        for el in 'CH':
            i0=np.where(sym0==el)[0]; i1=np.where(sy==el)[0]; Dm=((y0[i0,None]-yy[None,i1])**2).sum(-1); r,cc=linear_sum_assignment(Dm); perm[i0[r]]=i1[cc]
        rms=np.sqrt(((yy[perm]-y0)**2).sum(1).mean())
        if best is None or rms<best[0]: best=(rms,perm)
    return x[best[1]],best[0]
far=np.where((dc>12)&(np.abs(coul)>3))[0][:15]
for q in far:
    d='/tmp/pent_raw/'+rows[q]
    xa,ra=match(*rd(d+'/m1/geometry.xyz')); xb,rb=match(*rd(d+'/m2/geometry.xyz'))
    r=np.linalg.norm(xa[:,None]-xb[None],axis=-1)/B2A; J2=qt@(1/r)@qt*H2M
    # dipole approx
    mu=qt@y0; 
    print(rows[q], 'coul %.1f'%coul[q], 'Jc mine %.1f'%jc[q],'Jc folder %.1f'%J2, 'dcom folder %.1f mine %.1f'%(np.linalg.norm(xa.mean(0)-xb.mean(0)),dc[q]), 'rms %.2f %.2f'%(ra,rb))
