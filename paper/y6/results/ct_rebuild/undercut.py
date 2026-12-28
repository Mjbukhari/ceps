import numpy as np, sys, json
sys.path.insert(0,'/home/user/cheap'); import certify_v6 as C
D=np.load('film4_feats.npz'); tw=np.load('film4_twist.npy'); P=D['pairs']
A=json.load(open('adaptive.json'))
for row in A:
    C.TD=set(row['pairs']); Hd=C.build(D['F'],list(D['keys']),P,D['rms'],D['Cw'],D['imgs'],tw,None); nle=2*Hd['ns']
    r,c,e=Hd['Erc']; cl=Hd['ecls']; ep=Hd['epair']; d=(r==c)&(cl=='CT energy')
    Hdiag=Hd['H'].diagonal(); lo=Hdiag[r[d]]-e[d]
    top=row['E'][0]+row['bound'][0]
    pairs_under=set(ep[d][lo<top]) - set(row['pairs'])
    print(f"{row['n_td']:2d} TDDFT pairs: lowest state certified at most {top/1000:.3f} eV; uncomputed pairs whose CT could still fall below it: {len(pairs_under)}")
