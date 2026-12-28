import pickle, numpy as np, scipy.sparse as sp, json
from scipy.sparse.linalg import eigsh
Hd=pickle.load(open('Hd.pkl','rb')); V=np.load('V3.npy')
H,er,ec,ev,ecl,meas,nle=Hd['H'],Hd['er'],Hd['ec'],Hd['ev'],Hd['ecl'],Hd['meas'],Hd['nle']
MM=json.load(open('/mnt/project-files/y6-results/unity_extract/film_monomers_full.json')); msites=set(int(m) for m in MM)
caps={'CT energy':662.,'neighbour shift':198.,'coupling J':62.,'LE-CT':145.,'S1-S2 mixing':72.,'CT-CT':4.,'site energy':527.}
site_meas=np.array([(cl=="site energy") and ((r//2) in msites) for cl,r in zip(ecl,er)])
unm=(~meas)|((ecl=="site energy")&~site_meas)
bar=np.where(unm,[max(e,caps.get(cl,e)) for e,cl in zip(ev,ecl)],ev)
n=H.shape[0]; x=np.abs(V[:,0]); w=x[er]*x[ec]; fac=np.where(er==ec,1.0,2.0)
def mat(b): E=sp.coo_matrix((b,(er,ec)),shape=(n,n)).tocsr(); return (E+E.T-sp.diags(E.diagonal())).tocsr()
b1=np.sum(fac*bar*w); bm=np.sum((fac*bar*w)[~unm]); bu=np.sum((fac*bar*w)[unm])
print(f'b1 {b1:.2f} = measured {bm:.2f} + unmeasured {bu:.2f}; weight unmeasured sum {np.sum((fac*w)[unm]):.2e}, measured {np.sum((fac*w)[~unm]):.3f}')
rho=lambda b: np.linalg.norm(mat(b)@x)
print('rho1', round(rho(bar),2), 'measured-only', round(rho(np.where(unm,0,bar)),2))
for k in [2,3,5,10]:
    bb=np.where(unm,bar*k,bar); print(f'caps x{k}: rho1 {rho(bb):.1f}  b1 {np.sum(fac*bb*w):.1f}')
# classes of unmeasured contribution
for cl in caps:
    m=unm&(ecl==cl); print(cl, 'unmeas count',m.sum(),'contrib b1 %.3f'%np.sum((fac*bar*w)[m]))
# lower bounds
Hh=H.tocsr() if sp.issparse(H) else sp.csr_matrix(H)
E=mat(bar); r=np.asarray(E.sum(1)).ravel()
lo=eigsh(Hh-sp.diags(r),k=1,which='SA')[0][0]; print('Thm4(ii) w=1 lower bound lambda1 >=',round(lo,1))
# Gershgorin rows
A=abs(Hh); d=Hh.diagonal(); off=np.asarray(A.sum(1)).ravel()-abs(d)
g=d-r-off  # r includes diag bar
print('Gershgorin rows below 1455:',(g<1455).sum(),'of',n,' min g',g.min().round(0))
# with diag-only uncertainty (if off-diag exact)
print('rows with d - eps_ii < 1455 :',(d-E.diagonal()<1455).sum(), 'LE rows',((d-E.diagonal()<1455)[:nle]).sum())
np.save('rsum.npy',r)
# localisation numbers for state 1
mol_w=x[:nle:2]**2+x[1:nle:2]**2
print('max amp', x.max().round(3), 'IPR participation', round(1/np.sum(x**4),2))
# elements carrying fraction of b1
c=np.sort(fac*bar*w)[::-1]; cs=np.cumsum(c)/c.sum()
print('elements for 90/99/99.9% of b1:',[int(np.searchsorted(cs,q))+1 for q in (0.9,0.99,0.999)])
