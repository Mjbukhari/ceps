import pickle,numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import eigh
g=pickle.load(open('canon.pkl','rb')); t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb')); G=pickle.load(open('gauge.pkl','rb'))
qt=D['qt']; L=g['L']; M=g['mols']; N=800; X=np.array([M[i+1]['fit'] for i in range(N)]); com=X.mean(1)
listed=set((min(a,b)-1,max(a,b)-1) for a,b in t['P'])
tree=cKDTree(com%L,boxsize=L); cand=sorted(tree.query_pairs(32.0))
far=[(a,b) for a,b in cand if (a,b) not in listed]
Jf=[];dd=[]
for a,b in far:
    d=com[b]-com[a]; s=-L*np.round(d/L); r=np.linalg.norm(X[a][:,None]-X[b][None]-s,axis=-1)/0.52917721
    Jf.append(qt@(1/r)@qt*27211.386); dd.append(np.linalg.norm(d+s))
Jf=1.136*np.array(Jf)*np.array([G['s'][a]*G['s'][b] for a,b in far])*0+1.136*np.array(Jf)  # in reference gauge, his J gauged to Jc gauge
# truth gauge Jg is in Jc gauge already -> combine directly
P=np.array(t['P'])-1; H=np.diag(t['site']); H[P[:,0],P[:,1]]=G['Jg']; H[P[:,1],P[:,0]]=G['Jg']
w0=eigh(H,eigvals_only=True,subset_by_index=[0,2])
F=np.array(far); H2=H.copy(); H2[F[:,0],F[:,1]]=Jf; H2[F[:,1],F[:,0]]=Jf
w1=eigh(H2,eigvals_only=True,subset_by_index=[0,2])
print('far pairs',len(far),'|J|>1:',(np.abs(Jf)>1).sum(),'>3:',(np.abs(Jf)>3).sum(),'>5:',(np.abs(Jf)>5).sum(),'max %.1f'%np.abs(Jf).max())
print('lowest3 with list only',np.round(w0,1),' + far Jc',np.round(w1,1),' shift',np.round(w1-w0,2))
