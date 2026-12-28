import sys, numpy as np, itertools
from scipy.spatial import cKDTree
def contacts(X, box, core, cut=5.0):
    """min core heavy-atom distance for every molecule pair under PBC (Angstrom). returns dict (i,j,img)->d"""
    nm=len(X); C=X[:,core,:]; B=np.array(box)
    imgs=[np.array(t)@B for t in itertools.product([-1,0,1],repeat=3)]
    com=C.mean(1); out={}
    trees=[cKDTree(C[j]) for j in range(nm)]
    for i in range(nm):
        for j in range(nm):
            for ti,T in enumerate(imgs):
                if i==j and not T.any(): continue
                if np.linalg.norm(com[i]-(com[j]+T))>35: continue
                d,_=trees[j].query(C[i]-T, distance_upper_bound=cut)
                if np.isfinite(d).any(): out[(i,j,ti)]=float(d.min()), float(np.linalg.norm(com[i]-com[j]-T))
    return out
if __name__=='__main__':
    for f in sys.argv[1:]:
        d=np.load(f); X=d['X']; box=d['box']
        core=np.load('/home/user/film/cell221.npz')['core']
        H=[i for i in core]  # heavy core atoms only (core list is heavy)
        c=contacts(X, box, core)
        ds=np.array([v[0] for v in c.values()])
        print(f, 'pairs<5A per molecule', round(len(c)/len(X),2), 'min dist quartiles', np.percentile(ds,[0,25,50,75]).round(2), ' n<3.6A per mol', round((ds<3.6).sum()/len(X),2))
