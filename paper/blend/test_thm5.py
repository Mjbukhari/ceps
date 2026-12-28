import numpy as np, sys
def trial(seed, q, theta=0.5, N=40, npair=60, kI=3, steps=10):
    rng=np.random.default_rng(seed)
    d=np.sort(rng.uniform(0,10,N)); d[:kI]-=1.0          # target states sit below a gap
    A=rng.standard_normal((N,N)); H=np.diag(d)+0.05*(A+A.T)/2
    P=[rng.choice(N,4,replace=False) for _ in range(npair)]
    nu=max(sum(i in I for I in P) for i in range(N))
    def blk(I,s):
        B=rng.standard_normal((4,4)); B=(B+B.T)/2; B*=s/np.linalg.norm(B); M=np.zeros((N,N)); M[np.ix_(I,I)]=B; return M
    scale=rng.uniform(0.005,0.04)
    E=[blk(I,scale*rng.uniform(0.2,1)) for I in P]
    w0=np.linalg.eigvalsh(H); a=w0[0]-5; b=(w0[kI-1]+w0[kI])/2
    delta=0.5*(w0[kI]-b)                                   # assumed gap, verified below
    ebar=max(np.linalg.norm(e,'fro') for e in E)
    kappa=nu**2*ebar**2/delta**2
    s=theta*(1-q*q)/4; gam=(1+1/s)*kappa*(1+q)**2
    beta=2*(gam+theta*q*q*(1+s))/(theta*(1-q*q)); rho=1-theta*(1-q*q)/4
    f=lambda x: 1/(1+np.exp((x-(w0[kI-1]+b)/2)/0.02))     # smooth count, transition inside window
    fp=lambda x: f(x)*(1-f(x))/0.02
    out=dict(ratios=[],bound_ok=True,gap_ok=True,errs=[],bounds=[])
    Xi_prev=None
    for n in range(steps):
        Et=sum(E)
        for t in np.linspace(0,1,21):
            w=np.linalg.eigvalsh(H+t*Et)
            if (w<=b).sum()!=kI or (w[kI]<b+delta) or w[kI-1]>b: out['gap_ok']=False
        w,V=np.linalg.eigh(H+Et); Pn=V[:,:kI]@V[:,:kI].T
        eta=np.array([np.linalg.norm(e@Pn,'fro')**2 for e in E]); m=np.array([np.linalg.norm(e,'fro')**2 for e in E])
        xi=eta+beta*m; Xi=xi.sum()
        if Xi_prev is not None: out['ratios'].append(Xi/Xi_prev)
        Xi_prev=Xi
        # error bound (no Taylor remainder): |tr f(Hh)-tr f(H)| <= ||f'||_inf sqrt(2 kI nu Xi)
        err=abs(f(w).sum()-f(w0).sum()); fpinf=fp(np.linspace(-20,20,200001)).max()
        bd=fpinf*np.sqrt(2*kI*nu*Xi); out['errs'].append(err); out['bounds'].append(bd)
        if err>bd: out['bound_ok']=False
        # Doerfler marking
        order=np.argsort(-xi); c=np.cumsum(xi[order]); M=order[:np.searchsorted(c,theta*Xi)+1]
        for k in M:   # inexact upgrade: random new block, ||new||_F = q ||old||_F * u, u in [0,1]
            nrm=np.linalg.norm(E[k],'fro')*q*rng.uniform(0.5,1)
            E[k]=blk(P[k],nrm)
    return out,rho,nu,kappa
if __name__=='__main__':
    for q in (0.3,0.5,0.8):
        worst=0; nok=0; nbound=0; ntot=0; nskip=0; worst_err_ratio=0
        for seed in range(200):
            o,rho,nu,kap=trial(seed,q)
            if not o['gap_ok']: nskip+=1; continue
            ntot+=len(o['ratios']); worst=max(worst,max(o['ratios']))
            nok+=sum(r<=rho+1e-12 for r in o['ratios']); nbound+=o['bound_ok']
            worst_err_ratio=max(worst_err_ratio,max(e/bd for e,bd in zip(o['errs'],o['bounds'])))
        print(f'q={q}: proven rate {rho:.3f}; contraction held in {nok}/{ntot} steps, worst ratio {worst:.3f}; '
              f'error bound held in {nbound}/{200-nskip} runs, worst err/bound {worst_err_ratio:.3f}; runs without the gap (skipped) {nskip}')
