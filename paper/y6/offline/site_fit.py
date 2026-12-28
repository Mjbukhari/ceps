from load import *
G=np.load('gfn2_film4.npz'); O=G['orb']; Q=G['charges']   # orb cols: H-2,H-1,H,L,L+1,L+2 (meV)
gap=O[:,3]-O[:,2]; eH=O[:,2]; eL=O[:,3]; gapL1=O[:,4]-O[:,2]; dL=O[:,4]-O[:,3]
th=np.abs(FILM['tw']); th=np.minimum(th,180-th); thmax=th.max(1); thmin=th.min(1)
ms=np.array(sorted(MONO)); E=np.array([MONO[m]['E'] for m in ms]); f=np.array([MONO[m]['f'][0] for m in ms])
print('gap stats all',np.percentile(gap,[0,5,50,95,100]).round())
for t in (0,1):
    y=E[:,t]
    print('S%d corr: gap %.2f  eH %.2f eL %.2f  L+1 gap %.2f  dL %.2f  twistmax %.2f'%(t+1,*[np.corrcoef(y,v[ms])[0,1] for v in (gap,eH,eL,gapL1,dL,thmax)]))
def loo(X,y,lam=0.0):
    n=len(y); res=np.zeros(n)
    for i in range(n):
        m=np.arange(n)!=i; A=X[m]; co=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@y[m]); res[i]=y[i]-X[i]@co
    return res
feats={'const':np.ones(4000),'gap':gap,'gapL1':gapL1,'cos2_1':np.cos(np.radians(th[:,0]))**2,'cos2_2':np.cos(np.radians(th[:,1]))**2,'eH':eH,'eL':eL}
for t in (0,1):
    y=E[:,t]
    for names in (['const','gap'],['const','gap','gapL1'],['const','gap','gapL1','cos2_1','cos2_2'],['const','eH','eL','gapL1'],['const','eH','eL','gapL1','cos2_1','cos2_2']):
        X=np.c_[[feats[k][ms] for k in names]].T; r=loo(X,y)
        reg=thmax[ms]<=45
        print('S%d %-45s LOO rms %.0f max %.0f | flat rms %.0f max %.0f | twisted rms %.0f max %.0f'%(t+1,'+'.join(names),np.sqrt((r**2).mean()),np.abs(r).max(),np.sqrt((r[reg]**2).mean()),np.abs(r[reg]).max(),np.sqrt((r[~reg]**2).mean()),np.abs(r[~reg]).max()))
