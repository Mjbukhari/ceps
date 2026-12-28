import sys, numpy as np, pickle
from scipy.spatial import cKDTree
g=pickle.load(open(sys.argv[1],'rb')); t=pickle.load(open(sys.argv[2],'rb')); L=g['L']; M=g['mols']; N=len(M)
X=np.array([M[i+1]['xyz'] for i in range(N)]); com=X.mean(1)
heavy=(g['sym']=='C')
def pairgeo(a,b):
    d=com[b]-com[a]; s=-L*np.round(d/L); xb=X[b]+s
    r=np.linalg.norm(X[a][:,None]-xb[None],axis=-1); rc=r[np.ix_(heavy,heavy)]
    return np.linalg.norm(d+s), r.min(), rc.min(), s
listed=set()
dc=[];da=[];dcc=[]
for a,b in t['P']:
    c,m,cc,_=pairgeo(a-1,b-1); dc.append(c);da.append(m);dcc.append(cc); listed.add((min(a,b)-1,max(a,b)-1))
dc,da,dcc=map(np.array,(dc,da,dcc)); J=np.abs(t['J'])
print('listed: COM %.1f-%.1f, atom %.2f-%.2f, CC %.2f-%.2f'%(dc.min(),dc.max(),da.min(),da.max(),dcc.min(),dcc.max()))
for cut in (3,3.5,4,5,5.5,6,8): print(' CC<%.1f'%cut,(dcc<cut).sum())
# all pairs by COM minimum image within 20 A
tree=cKDTree(com%L,boxsize=L); cand=tree.query_pairs(20.0)
allp=[]
for a,b in cand:
    c,m,cc,_=pairgeo(a,b); allp.append((a,b,c,m,cc,(a,b) in listed))
A=np.array(allp)
for cut in (4,5,5.5,6,7,8):
    sel=A[:,4]<cut; print('all pairs CC<%.1f: %d, of which listed %d'%(cut,sel.sum(),A[sel,5].sum()))
print('listed pairs beyond COM 20:', len(listed)-A[:,5].sum())
# J vs distance
for lo,hi in ((0,4),(4,5.5),(5.5,7),(7,10),(10,30)):
    s=(dcc>=lo)&(dcc<hi); print('CC %4.1f-%4.1f n=%4d |J| median %.1f max %.1f'%(lo,hi,s.sum(),np.median(J[s]) if s.any() else 0,J[s].max() if s.any() else 0))
pickle.dump(dict(dcom=dc,datom=da,dcc=dcc,allp=A,com=com,X=X),open(sys.argv[3],'wb'))
