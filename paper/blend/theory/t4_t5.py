"""t4: Markov simultaneous guarantee (Theorem C3) with dependent heavy-tailed errors.
t5: eigensolver term of the error decomposition: a loose Ritz pair (theta~, r~) has an eigenvalue within ||r~||,
and the lowest eigenvalue within ||r~||^2/gap (Kato-Temple) when theta~ is below the second eigenvalue's lower bound."""
import numpy as np, json
rng=np.random.default_rng(3); out={}
# t4
viol=0; T=20000; M=400
w=rng.dirichlet(np.ones(M))*rng.uniform(0.5,2); m=rng.uniform(1,10,M)        # weights, mean abs errors
Z=np.mean(np.abs(rng.standard_t(2.5,400000)+rng.standard_t(2.5,400000)))
for t in range(T):
    g=rng.standard_t(2.5)                                                      # common factor -> strong dependence
    e=np.abs(rng.standard_t(2.5,M)+g)/Z*m                                     # mean |e_j| = m_j, dependent through g
    S=np.sum(w*e)
    viol+= S>3*np.sum(w*m)
emp=viol/T; out['t4']=dict(trials=T,empirical=emp,markov_bound=1/3)
# t5
f1=f2=0; K=3000
for t in range(K):
    n=rng.integers(20,80); A=rng.normal(0,1,(n,n)); H=(A+A.T)/2; ev,V=np.linalg.eigh(H)
    x=V[:,0]+rng.normal(0,0.05,n); x/=np.linalg.norm(x); th=x@H@x; r=np.linalg.norm(H@x-th*x)
    f1+= np.min(np.abs(ev-th))>r+1e-12
    gap=ev[1]-th
    if gap>0: f2+= abs(th-ev[0])> r*r/gap+1e-12
out['t5']=dict(trials=K,residual_failures=int(f1),kato_temple_failures=int(f2))
print(out); json.dump(out,open('t4_t5.json','w'),indent=1)
