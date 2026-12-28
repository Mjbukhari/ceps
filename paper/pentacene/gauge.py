import pickle,numpy as np
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']
J=t['J']; Jc=np.array([f['Jc'] for f in D]); N=len(t['site'])
W=np.zeros((N,N))
for (a,b),j,jc in zip(t['P'],J,Jc):
    w=np.sign(j*jc)*min(abs(j),abs(jc)); W[a-1,b-1]=W[b-1,a-1]=w
s=np.sign(np.linalg.eigh(W)[1][:,-1]); s[s==0]=1
# greedy refinement
for it in range(20):
    ch=0
    for i in range(N):
        if s[i]*(W[i]@s)<0: s[i]*=-1; ch+=1
    if ch==0: break
Jg=np.array([s[a-1]*s[b-1]*j for (a,b),j in zip(t['P'],J)])
agree=np.sign(Jg)==np.sign(Jc)
for thr in (0,1,3,5,10,20):
    m=np.abs(J)>thr; print('|J|>%2d: n=%4d sign(J gauged)==sign(Jc) %.4f'%(thr,m.sum(),agree[m].mean()))
bad=np.where(~agree & (np.abs(J)>5))[0]
for q in bad[:10]: print(t['P'][q], round(J[q],1), round(Jc[q],1), round(D[q]['d_atom'],2))
pickle.dump(dict(s=s,Jg=Jg),open('gauge.pkl','wb'))
H=np.diag(t['site'])
for (a,b),j in zip(t['P'],Jg): H[a-1,b-1]=H[b-1,a-1]=j
print('eig check', np.round(np.linalg.eigvalsh(H)[:5],3), np.round(np.linalg.eigvalsh(t['H'])[:5],3))
