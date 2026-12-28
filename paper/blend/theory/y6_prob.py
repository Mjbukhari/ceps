import pickle, numpy as np, scipy.sparse as sp, json
Hd=pickle.load(open('Hd.pkl','rb')); V=np.load('V3.npy')
H,er,ec,ev,ecl,meas,nle=Hd['H'],Hd['er'],Hd['ec'],Hd['ev'],Hd['ecl'],Hd['meas'],Hd['nle']
MM=json.load(open('/mnt/project-files/y6-results/unity_extract/film_monomers_full.json')); msites=set(int(m) for m in MM)
caps={'CT energy':662.,'neighbour shift':198.,'coupling J':62.,'LE-CT':145.,'S1-S2 mixing':72.,'CT-CT':4.,'site energy':527.}
site_meas=np.array([(cl=="site energy") and ((r//2) in msites) for cl,r in zip(ecl,er)])
unm=(~meas)|((ecl=="site energy")&~site_meas)
bar=np.where(unm,[max(e,caps.get(cl,e)) for e,cl in zip(ev,ecl)],ev)
n=H.shape[0]; x=np.abs(V[:,0]); w=x[er]*x[ec]; fac=np.where(er==ec,1.0,2.0)
def mat(b): E=sp.coo_matrix((b,(er,ec)),shape=(n,n)).tocsr(); return (E+E.T-sp.diags(E.diagonal())).tocsr()
bc=np.sum((fac*bar*w)[~unm]); bu=np.sum((fac*bar*w)[unm])
rc=np.linalg.norm(mat(np.where(unm,0,bar))@x); ru=np.linalg.norm(mat(np.where(unm,bar,0))@x)
print(f'b_c {bc:.2f} b_u {bu:.3f} rho_c {rc:.1f} rho_u(caps) {ru:.1f}')
for frac in (1.0,0.5,0.3):
  Mu=frac*bu; su=frac*ru
  for t in (1,5,10):
    print(f'rms/mean = {frac} x cap: P(lambda1 > theta+b_c+{t}) <= {min(1,Mu/t):.3f};  P(no eigenvalue within rho_c+{10*t}) <= {min(1,(su/(10*t))**2):.3f}')
