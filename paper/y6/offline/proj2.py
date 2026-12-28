from load import *
import pickle; C=pickle.load(open('class.pkl','rb'))
Hd=FM.build(FILM,{m:dict(E=v['E']) for m,v in MONO.items()},BLOCKS,S,bar_floor=C['floor'],pair_class=C['pair_class'],site_override=C['site'])
w,V=FM.lowest(Hd['H'],4); er,ec,ev,ecl,ep=Hd['er'],Hd['ec'],Hd['ev'],Hd['ecl'],Hd['ep']; M=S.EPS_MEAS
MB=float(__import__('os').environ.get('MB','0')) or None
mb={'coupling J':M['J'],'LE-CT':M['lect'],'CT energy':M['ct'],'CT-CT':M['ctct'],'neighbour shift':M['shift'],'S1-S2 mixing':M['intra'],'site energy':M['site']}
import scipy.sparse as sp
def resid(evv,s):
    Es=sp.coo_matrix((evv,(er,ec)),shape=Hd['H'].shape).tocsr(); Es=Es+Es.T-sp.diags(Es.diagonal()); return np.linalg.norm(Es@np.abs(V[:,s]))
for s in range(3):
    x=np.abs(V[:,s]); con=ev*x[ec]*(x[er]) ; 
    # pairs ranked by first-order weight
    pw={}
    for e_,r,c,p in zip(ev,er,ec,ep):
        if p>=0: pw[p]=pw.get(p,0)+e_*x[r]*x[c]*(1 if r==c else 2)
    rank=sorted(pw,key=lambda p:-pw[p])
    out=[]
    for N in (0,8,16,32,64):
        sel=set(rank[:N]); evv=np.array([(MB if MB else mb.get(cl,e_)) if ((p in sel) or (p==-1 and cl=='site energy' and e_<=6)) else e_ for e_,cl,p in zip(ev,ecl,ep)])
        out.append((N,round(resid(evv,s)),sum(1 for p in rank[:N] if p not in Hd['measured_pairs'])))
    print('state',s+1,round(w[s]),'residual if top-N pairs at TDDFT bars (N, residual, new pairs needed):',out)
