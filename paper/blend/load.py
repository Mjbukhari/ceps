import glob, numpy as np, pickle
HA=27.211386
mols,pairs=pickle.load(open('/home/user/work/code/sheet.pkl','rb'))
def kind(p): return ''.join(sorted('PT'[mols[x]['n_rings']==4] for x in (p['i'],p['j'])))
files={}
for f in glob.glob('/tmp/zipdata/*/out/pair_*.npz')+glob.glob('/tmp/zipdata/final_all/final all/out*/pair_*.npz'):
    files[f.split('/')[-1]]=f
blocks={}
for n,f in files.items():
    i,j=int(n[5:9]),int(n[10:14]); blocks[(i,j)]=dict(np.load(f))
BLIND=[(10,20),(46,48),(97,98)]
pidx={(p['i'],p['j']):p for p in pairs}
