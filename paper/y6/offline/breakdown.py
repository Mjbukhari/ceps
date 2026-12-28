from load import *
import scipy.sparse as sp, pickle
HD0=FM.build(FILM,{},{},S); rows,fac=FM.model_check(HD0,MONO,BLOCKS,P,S)
Hd=FM.build(FILM,{m:dict(E=v['E']) for m,v in MONO.items()},BLOCKS,S,bar_floor=fac)
w,V=FM.lowest(Hd['H'],6)
er,ec,ev,ecl,ep=Hd['er'],Hd['ec'],Hd['ev'],Hd['ecl'],Hd['ep']; nle=Hd['nle']
meas=set(Hd['measured_pairs'])
for s in range(3):
    x=np.abs(V[:,s]); Es=Hd['Es']; EX=Es@x; eta=np.linalg.norm(EX)
    # residual^2 contributions: sum_i (sum_j eps_ij x_j)^2 ; attribute by element via eps_ij x_j * EX_i
    fac2=np.where(er==ec,1.0,1.0)
    contrib=np.zeros(len(ev))
    # for entry (r,c) symmetric: contributes eps*x_c to row r and eps*x_r to row c
    contrib = ev*x[ec]*EX[er] + np.where(er!=ec, ev*x[er]*EX[ec], 0)
    tot=contrib.sum()
    lab=np.array([ (cl+(' [measured pair]' if p in meas else (' [site]' if p==-1 else ' [model pair]'))) for cl,p in zip(ecl,ep)])
    print(f'state {s+1} E {w[s]:.0f} residual {eta:.0f} (check {np.sqrt(tot):.0f})')
    for L in sorted(set(lab), key=lambda L:-contrib[lab==L].sum())[:8]:
        print('   %-40s %5.1f%%'%(L, 100*contrib[lab==L].sum()/tot))
    top=np.argsort(-contrib)[:8]
    for t in top: print('     elt',ecl[t],'pair',ep[t],'rows',er[t],ec[t],'bar',round(ev[t]),'share %.1f%%'%(100*contrib[t]/tot))
pickle.dump(dict(fac=fac),open('fac.pkl','wb'))
