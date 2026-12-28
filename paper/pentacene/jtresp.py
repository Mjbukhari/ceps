import pickle,numpy as np
g=pickle.load(open('canon.pkl','rb')); t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb')); G=pickle.load(open('gauge.pkl','rb'))
q=np.load('q_tresp.npy'); qm=D['qt']; print('corr qt mull vs tresp',np.corrcoef(q,qm)[0,1])
L=g['L']; M=g['mols']; P=t['P']; s=G['s']
def J(a,b,qq,key):
    xa=M[a][key]; xb=M[b][key]; d=xb.mean(0)-xa.mean(0); sh=-L*np.round(d/L)
    r=np.linalg.norm(xa[:,None]-xb[None]-sh,axis=-1)/0.52917721; return qq@(1/r)@qq*27211.386
Jt=np.array([J(a,b,q,'fit') for a,b in P]); Jta=np.array([J(a,b,q,'xyz') for a,b in P])
sg=np.array([s[a-1]*s[b-1] for a,b in P]); coul=t['parts'][:,1]*sg; Jg=G['Jg']
jc=np.array([f['Jc'] for f in D['F']]); dc=np.array([f['d_com'] for f in D['F']])
for name,x in (('Mulliken',jc),('TrESP rigid',Jt),('TrESP actual',Jta)):
    c=np.sum(coul*x)/np.sum(x*x); r=np.abs(coul-c*x); r1=np.abs(coul-x)
    print('%-13s scale %.3f  vs Coulomb MAE(scaled) %.2f  MAE(unscaled) %.2f  max %.1f | far(COM>10) MAE %.2f'%(name,c,r.mean(),r1.mean(),r.max(),r[dc>10].mean()))
pickle.dump(dict(Jt=Jt,Jta=Jta,coul=coul),open('jtresp.pkl','wb'))
