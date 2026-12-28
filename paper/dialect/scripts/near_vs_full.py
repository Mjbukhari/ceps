import numpy as np, sys
HA=27211.386
def load(d):
    H=np.load(d+'/exciton_hamiltonian.npy')*HA
    lab=[l.split() for l in open(d+'/exciton_basis.txt') if not l.startswith('#')]
    key=[(l[1],int(l[2]),int(l[3]),int(l[4])) for l in lab]
    return H,key
Hf,kf=load(sys.argv[1]); Hn,kn=load(sys.argv[2])
pos={k:i for i,k in enumerate(kf)}; idx=[pos[k] for k in kn]
Hs=Hf[np.ix_(idx,idx)]
print('max |element diff| near-only vs full (meV):', abs(Hs-Hn).max())
print('lowest 5 full   ', np.round(np.linalg.eigvalsh(Hf)[:5],2))
print('lowest 5 near   ', np.round(np.linalg.eigvalsh(Hn)[:5],2))
