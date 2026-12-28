import pickle,numpy as np
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']; G=pickle.load(open('gauge.pkl','rb'))
s=G['s']; P=t['P']; pr=t['parts']; sg=np.array([s[a-1]*s[b-1] for a,b in P]); coul=pr[:,1]*sg
jc=np.array([f['Jc'] for f in D]); dc=np.array([f['d_com'] for f in D]); N=800
m=(np.abs(jc)>2)&(np.abs(coul)>1)&(np.sign(coul)==np.sign(jc))
y=np.log(np.abs(coul[m]/jc[m])); A=np.zeros((m.sum(),N))
for r,q in enumerate(np.where(m)[0]): a,b=P[q]; A[r,a-1]+=1; A[r,b-1]+=1
lc=np.linalg.lstsq(A,y,rcond=None)[0]
print('n',m.sum(),'raw sd of log ratio %.3f, after per-molecule factors sd %.3f'%(y.std(),(y-A@lc).std()))
c=np.exp(lc); print('per-molecule factor c: median %.3f, 10-90%% %.3f-%.3f'%(np.median(c),*np.percentile(c,[10,90])))
# test on long-range only, train on short? cross-validate: fit factors on half pairs, test other half
rng=np.random.default_rng(1); idx=np.where(m)[0]; perm=rng.permutation(len(idx)); h=len(idx)//2
tr,te=perm[:h],perm[h:]
lc2=np.linalg.lstsq(A[tr],y[tr],rcond=None)[0]; print('CV: test sd raw %.3f -> with factors %.3f'%(y[te].std(),(y[te]-A[te]@lc2).std()))
# correlation of factor with site energy
site=t['site']; print('corr(log c, site)',np.corrcoef(lc,site)[0,1])
