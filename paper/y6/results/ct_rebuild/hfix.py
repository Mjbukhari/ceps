import numpy as np
from scipy.spatial.distance import cdist
from mapping import kabsch
def fix_h(sym,Xref,heavy_new):
    """Place H atoms by local Kabsch of each parent heavy atom's neighbourhood (ref -> new)."""
    sym=list(sym); hv=np.array([s!='H' for s in sym]); Hv=np.where(hv)[0]; Hi=np.where(~hv)[0]
    Xn=Xref.copy(); Xn[hv]=heavy_new
    D=cdist(Xref[Hv],Xref[Hv])
    for i in Hi:
        p=Hv[np.argmin(np.linalg.norm(Xref[Hv]-Xref[i],axis=1))]; k=list(Hv).index(p)
        nb=[Hv[j] for j in np.argsort(D[k])[:4]]          # parent + 3 nearest heavy neighbours
        R,t=kabsch(Xref[nb],Xn[nb]); Xn[i]=Xref[i]@R.T+t
    return Xn
