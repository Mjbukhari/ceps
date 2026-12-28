from load import *
TW_CUT=45.0
th=np.abs(FILM['tw']); th=np.minimum(th,180-th).max(1); anom_mol=th>TW_CUT
pair_class=(anom_mol[P[:,0].astype(int)]|anom_mol[P[:,1].astype(int)]).astype(int)
HD0=FM.build(FILM,{},{},S); rows,_=FM.model_check(HD0,MONO,BLOCKS,P,S)
def reliable(r):
    n=r['pair']; cap=BL[n]['cap']; a,b=r['rows']
    ok=all(cap[q]>=0.95 for q in (a,b) if q<4) and all(cap[q]>=0.9 for q in (a,b) if q>=4)
    return ok
floor={}; stats={}
for r in rows:
    if not reliable(r): continue
    k=(r['element'],int(pair_class[r['pair']])); floor[k]=max(floor.get(k,0),abs(r['error'])); stats.setdefault(k,[]).append(abs(r['error']))
for k in sorted(stats): print(k,'n',len(stats[k]),'median %.0f max %.0f'%(np.median(stats[k]),max(stats[k])))
print('anomalous molecules in film',anom_mol.sum(),'pairs',pair_class.sum())
# site energies by class
base,dg=FM.model_site_base(FILM['tw']); ms=np.array(sorted(MONO)); E=np.array([MONO[m]['E'] for m in ms])
so=dict(E=np.zeros((4000,2)),eps=np.zeros((4000,2)))
for c in (0,1):
    sel=anom_mol[ms]==c; d=E[sel]-base[ms[sel]]
    for t in (0,1):
        x=d[:,t]; ho=np.array([x[i]-np.delete(x,i).mean() for i in range(len(x))]); off,eps=x.mean(),np.abs(ho).max()
        so['E'][anom_mol==c,t]=base[anom_mol==c,t]+off; so['eps'][anom_mol==c,t]=eps
        print('site class',c,'S%d'%(t+1),'n',sel.sum(),'offset %.0f heldout rms %.0f max %.0f'%(off,np.sqrt((ho**2).mean()),eps))
import pickle; pickle.dump(dict(floor=floor,pair_class=pair_class,site=so,anom_mol=anom_mol),open('class.pkl','wb'))
Hd=FM.build(FILM,{m:dict(E=v['E']) for m,v in MONO.items()},BLOCKS,S,bar_floor=floor,pair_class=pair_class,site_override=so)
c=FM.certify(Hd,4)
for s in c['states']: print(s['state'],round(s['E_meV']),'first',round(s['first_order_meV']),'resid',round(s['residual_meV']),'upper',round(s['upper_bound_meV']),'CT',round(s['ct_weight'],2),s['top_molecules'][0])
