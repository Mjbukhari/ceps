import pickle, numpy as np, scipy.sparse as sp, json
Hd=pickle.load(open('Hd.pkl','rb')); V=np.load('V3.npy')
H,er,ec,ev,ecl,meas,nle=Hd['H'],Hd['er'],Hd['ec'],Hd['ev'],Hd['ecl'],Hd['meas'],Hd['nle']
MM=json.load(open('/mnt/project-files/y6-results/unity_extract/film_monomers_full.json')); msites=set(int(m) for m in MM)
caps={'CT energy':662.,'neighbour shift':198.,'coupling J':62.,'LE-CT':145.,'S1-S2 mixing':72.,'CT-CT':4.,'site energy':527.}
site_meas=np.array([(cl=="site energy") and ((r//2) in msites) for cl,r in zip(ecl,er)])
unm=(~meas)|((ecl=="site energy")&~site_meas)
bar=np.where(unm,[max(e,caps.get(cl,e)) for e,cl in zip(ev,ecl)],ev)
n=H.shape[0]; d=H.diagonal()
dg=er==ec
def rowbar(b,mask): return np.bincount(er[mask&dg],weights=b[mask&dg],minlength=n)
site=rowbar(bar,ecl=='site energy'); shift=rowbar(bar,ecl=='neighbour shift'); cte=rowbar(bar,ecl=='CT energy')
allb=rowbar(bar,np.ones_like(dg))
print('diag classes:',set(ecl[dg]))
LE=np.arange(n)<nle
print('LE rows: d-allbar<1455:',((d-allb<1455)&LE).sum(),' CT rows:',((d-allb<1455)&~LE).sum())
# scenario: all site energies measured (1 meV)
b2=np.where(ecl=='site energy',1.0,bar); a2=rowbar(b2,np.ones_like(dg))
print('all sites measured: LE rows below', ((d-a2<1455)&LE).sum(), ' CT rows below', ((d-a2<1455)&~LE).sum())
# scenario: all sites measured and shift bars at crystal-level 45 meV
b3=np.where(ecl=='neighbour shift',np.minimum(bar,45.0),b2); a3=rowbar(b3,np.ones_like(dg))
print('sites measured + shift bars 45: LE below',((d-a3<1455)&LE).sum(),' CT below',((d-a3<1455)&~LE).sum())
# CT rows: CT energy caps 662 -> below?
print('CT rows d-cte<1455:',((d-cte<1455)&~LE).sum(), 'min CT diag',d[~LE].min().round(0))
# number of neighbours per LE row, typical shift bar sum
print('median shift bar per LE row',np.median(shift[LE]),' median site bar',np.median(site[LE]))
print('model LE diag of the 17 most twisted molecules:')
tw=np.load('/home/user/y6off/y6ceps/model/film4_twist.npy'); a=np.abs(tw); t=np.minimum(a,180-a).max(1)
for m in np.argsort(-t)[:17]: print(m, round(t[m],1), 'meas' if m in msites else 'unmeas', round(d[2*m]), round(allb[2*m]))
