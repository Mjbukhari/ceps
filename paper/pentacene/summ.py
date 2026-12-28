import json,glob,numpy as np
R=[json.load(open(f'run_jc_24_{s}.json')) for s in range(10)]
def mx(L,s): return max(L[s][0]), max(L[s][1])
for s in (0,10,20,40,80,160,200):
    ce=[mx(r['cert'],s)[0] for r in R]; cb=[mx(r['cert'],s)[1] for r in R]
    ae=[mx(r['atom'],s)[0] for r in R]; co=[mx(r['com'],s)[0] for r in R]; ra=[np.mean([max(x[s][0]) for x in r['random']]) for r in R]
    print('n=%3d cert err med %.2f (max %.2f) bound med %.1f | atom %.2f com %.2f random %.2f'%(s,np.median(ce),np.max(ce),np.median(cb),np.median(ae),np.median(co),np.median(ra)))
# steps for true error <1 meV and bound <10, <5, <1
def first(L,f): 
    for i,x in enumerate(L):
        if f(x): return i
    return None
for name,f in (('err<1',lambda x:max(x[0])<1),('bound<10',lambda x:max(x[1])<10),('bound<5',lambda x:max(x[1])<5),('bound<1',lambda x:max(x[1])<1)):
    print(name,[first(r['cert'],f) for r in R])
rat=[max(s[1])/max(max(s[0]),1e-9) for r in R for s in r['cert'][:80]]
print('bound/true ratio over first 80 steps: median %.1f min %.1f'%(np.median(rat),np.min(rat)))
print('true at n0 per seed',[round(mx(r['cert'],0)[0],2) for r in R],'bound n0',[round(mx(r['cert'],0)[1],1) for r in R])
# fraction of initial error removed: steps until err below 10% of initial
print('steps to 10% of initial error',[first(r['cert'],lambda x,r=r:max(x[0])<0.1*max(r['cert'][0][0])) for r in R])
print('atom: steps to 10%',[first(r['atom'],lambda x,r=r:max(x[0])<0.1*max(r['atom'][0][0])) for r in R])
nchk=sum(len(L) for r in R for L in [r['cert'],r['atom'],r['com']]+r['random'])*3
print('state checks total',nchk)
