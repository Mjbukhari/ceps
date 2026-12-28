import numpy as np, sys, time
sys.path.insert(0,'/home/user/cheap'); import place as PL, film_channels as FC
D=np.load('/home/user/cheap/film4_feats.npz'); pairs=D['pairs']; Cw=D['Cw']; imgs=D['imgs']
t=time.time(); XA=[np.array([x for _,x in PL.place(Cw[s])[0]]) for s in range(len(Cw))]; print('placed',time.time()-t,flush=True)
out=np.zeros((len(pairs),2))
for n in range(len(pairs)):
    i,j,im=int(pairs[n,0]),int(pairs[n,1]),int(pairs[n,2]); xa=XA[i]; xb=XA[j]+imgs[im]
    out[n,0]=FC.delta(xa,xb)[0]; out[n,1]=FC.delta(xb,xa)[0]
    if n%3000==0: print(n,time.time()-t,flush=True)
np.save('/home/user/cheap/film4_dch.npy',out); print('done',time.time()-t, 'dch min %.0f 1%% %.0f median %.0f'%(out.min(),np.percentile(out,1),np.median(out)))
