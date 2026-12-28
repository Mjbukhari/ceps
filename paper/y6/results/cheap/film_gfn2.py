import numpy as np, sys, os, time
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,'/mnt/project-files/y6-kaggle/tools'); from trunc import truncate
from tblite.interface import Calculator
from multiprocessing import Pool
st=np.load('/mnt/project-files/y6-kaggle/y6-film-md/film_start.npz'); Z=list(st['Z'])
X=np.load('/mnt/project-files/y6-results/film_md_v2/film2_frame_0003ps.npz')['X'].astype(float)
num={'H':1,'C':6,'N':7,'O':8,'F':9,'S':16}
def one(i):
    s,x,na=truncate(Z,X[i]); c=Calculator('GFN2-xTB',np.array([num[a] for a in s]),x/0.529177); c.set('verbosity',0)
    r=c.singlepoint(); e=r.get('orbital-energies')*27.2114; occ=r.get('orbital-occupations'); h=np.where(occ>1)[0][-1]
    return i,e[h],e[h+1],na,len(s)
if __name__=='__main__':
    t=time.time(); out=np.zeros((len(X),4))
    with Pool(4) as p:
        for k,(i,eh,el,na,n) in enumerate(p.imap_unordered(one,range(len(X)),chunksize=8)):
            out[i]=[eh,el,na,n]
            if k%250==0: print(k,round(time.time()-t),flush=True)
    np.save('/home/user/cheap/film2_gfn2.npy',out); print('done',round(time.time()-t))
