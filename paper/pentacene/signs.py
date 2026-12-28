import pickle,numpy as np,itertools
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']
J=t['J']; Jc=np.array([f['Jc'] for f in D]); Jca=np.array([f['Jc_act'] for f in D])
print('corr |J| vs |Jc|',np.corrcoef(np.abs(J),np.abs(Jc))[0,1],' slope', np.sum(np.abs(J)*np.abs(Jc))/np.sum(Jc**2))
print('corr |J| vs |Jc_act|',np.corrcoef(np.abs(J),np.abs(Jca))[0,1])
print('sign agree J vs Jc raw (|J|>10):', np.mean(np.sign(J[np.abs(J)>10])==np.sign(Jc[np.abs(J)>10])))
for thr in (3,5,10,20):
    E={}
    for (a,b),j,jc in zip(t['P'],J,Jc):
        if abs(j)>thr and abs(jc)>thr: E[(min(a,b),max(a,b))]=np.sign(j)*np.sign(jc)
    adj={}
    for (a,b) in E: adj.setdefault(a,set()).add(b); adj.setdefault(b,set()).add(a)
    pos=neg=0
    for a in adj:
        for b,c in itertools.combinations(sorted(adj[a]),2):
            if a<b and b<c and c in adj.get(b,()):
                s=E[(a,b)]*E[(b,c)]*E[(a,c)]; pos+=s>0; neg+=s<0
    print('thr',thr,'edges',len(E),'triangles +',pos,'-',neg)
