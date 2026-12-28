import numpy as np, itertools, re, sys
f=sys.argv[1]
d=np.load(f); P,T,labs=d['P'],d['T'],list(d['labs'])
n=len(labs); N=P.shape[0]
ev=lambda H: np.linalg.eigvalsh(H)
lp,lt=ev(P),ev(T)
D=lp[:,:3]-lt[:,:3]
print('mean|d| low3',np.abs(D).mean().round(2),'rms',np.sqrt((D**2).mean()).round(2),'mean max',np.abs(D).max(1).mean().round(2),'lowest1',np.abs(D[:,0]).mean().round(2), 'signed mean',D.mean().round(2))
# gauge align by brute-force signs
S=np.array(list(itertools.product([1,-1],repeat=n-1)));S=np.hstack([np.ones((len(S),1)),S])
Pa=P.copy(); agree=[]
for c in range(N):
    W=P[c]*T[c]; np.fill_diagonal(W,0)
    sc=np.einsum('ka,ab,kb->k',S,W,S); s=S[np.argmax(sc)]
    Pa[c]=P[c]*np.outer(s,s)
    off=~np.eye(n,dtype=bool); big=np.abs(T[c])>5
    agree.append(np.mean(np.sign(Pa[c][off&big])==np.sign(T[c][off&big])))
agree=np.array(agree)
print('after alignment: sign agreement mean',agree.mean().round(3),'min',agree.min().round(3),'configs <0.95:',(agree<0.95).sum())
np.savez(f.replace('.npz','_al.npz'),P=Pa,T=T,labs=labs)
