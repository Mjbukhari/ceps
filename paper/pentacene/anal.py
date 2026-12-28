import pickle,numpy as np
t=pickle.load(open('truth.pkl','rb')); D=pickle.load(open('desc.pkl','rb'))['F']; G=pickle.load(open('gauge.pkl','rb'))
s=G['s']; P=t['P']; pr=t['parts']; sg=np.array([s[a-1]*s[b-1] for a,b in P])
coul=pr[:,1]*sg; rest=(pr[:,2]+pr[:,3]+pr[:,4])*sg; J=G['Jg']
jc=np.array([f['Jc'] for f in D]); jca=np.array([f['Jc_act'] for f in D]); da=np.array([f['d_atom'] for f in D]); dc=np.array([f['d_com'] for f in D])
c=np.sum(coul*jc)/np.sum(jc**2); print('coul ~ c*Jc, c=%.3f, resid MAE %.2f, max %.1f; |rest| MAE %.2f max %.1f'%(c,np.mean(np.abs(coul-c*jc)),np.abs(coul-c*jc).max(),np.mean(np.abs(rest)),np.abs(rest).max()))
c2=np.sum(coul*jca)/np.sum(jca**2); print('coul ~ c*Jc_act c=%.3f resid MAE %.2f'%(c2,np.mean(np.abs(coul-c2*jca))))
r=np.abs(coul-c*jc)
for lo,hi in ((0,6),(6,7),(7,8),(8,10),(10,20)):
    m=(dc>=lo)&(dc<hi); print('COM %2d-%2d n=%4d |coul| med %.1f  Jc-resid MAE %.2f max %.1f  rel %.2f'%(lo,hi,m.sum(),np.median(np.abs(coul[m])),r[m].mean(),r[m].max(),np.median(r[m]/np.abs(coul[m]))))
