import sys, numpy as np, re, pickle
rows=[l.rstrip('\n').split('\t') for l in open(sys.argv[1])][1:]
P=[];J=[];w={};dw=[];parts=[]
for r in rows:
    m=re.match(r'Dimer(\d+)_M(\d+)_M(\d+)',r[1]); k,a,b=map(int,m.groups())
    v=[float(x) for x in r[2:10]]
    wa=v[5]-v[0]/2; wb=v[5]+v[0]/2
    for mi,val in ((a,wa),(b,wb)): w.setdefault(mi,[]).append(val)
    P.append((a,b)); J.append(v[7]); parts.append(v)
spread=max(np.ptp(x) for x in w.values()); print('site consistency max spread meV',spread)
N=max(w); assert sorted(w)==list(range(1,N+1))
site=np.array([np.mean(w[i]) for i in range(1,N+1)])
J=np.array(J); parts=np.array(parts)
# check total = coul+exx+xc - wavg*S ?
print('total - (coul+exx+xc-wS) max', np.abs(J-(parts[:,1]+parts[:,2]+parts[:,3]-parts[:,4])).max(), np.abs(J-(parts[:,1]+parts[:,2]+parts[:,3]+parts[:,4])).max())
print('pairs',len(P),'unique',len(set(tuple(sorted(p)) for p in P)))
H=np.diag(site)
for (a,b),j in zip(P,J): H[a-1,b-1]=H[b-1,a-1]=j
e=np.linalg.eigvalsh(H); print('site mean %.1f sd %.1f min %.1f'%(site.mean(),site.std(),site.min()), 'lowest eig', np.round(e[:5],1), 'lowest sites', np.round(np.sort(site)[:5],1))
pickle.dump(dict(site=site,P=P,J=J,parts=parts,H=H),open(sys.argv[2],'wb'))
