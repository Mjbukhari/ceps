"""Full v2 pipeline on configuration blocks: calibration, element models, CT and site checks (held-out), film certificate."""
import os, json, subprocess, numpy as np, sys
env=dict(os.environ, BLOCKS='/home/user/cheap/config_blocks.json', CALIB='/home/user/cheap/calib_v2.json', EMODELS='/home/user/cheap/element_models_v2.json', OMP_NUM_THREADS='2')
run=lambda *a: print(subprocess.run([sys.executable,*a],env=env,capture_output=True,text=True,cwd='/home/user/cheap').stdout)
run('config_to_json.py'); run('calib.py'); run('fit_elements.py'); run('site_feats.py')
# CT energies: cheap physics model vs configuration CT diagonal, one pair held out
R={(r['pair'],r['ct']):r for r in json.load(open('/home/user/cheap/ct_rows_all.json'))}
B=json.load(open('/home/user/cheap/config_blocks.json'))
P=json.load(open('/mnt/project-files/y6-kaggle/y6-ceps-pairs-v2/pairs.json'))
y,x,pc=[],[],[]
for c,b in B.items():
    for i,nm in ((4,'CT_A->B'),(5,'CT_B->A')):
        if (c,nm) not in R: 
            # pair without a TDDFT-captured CT row: recompute the cheap terms via ct_model's formula is in ct_rows only for captured ones
            continue
        r=R[(c,nm)]; y.append(b['H'][i][i]); x.append(r['gap']+r['env']-r['veh']); pc.append(c)
y,x=np.array(y),np.array(x); e=[]
for k in range(len(y)):
    m=np.array([p!=pc[k] for p in pc]); e.append(y[k]-x[k]-np.mean(y[m]-x[m]))
e=np.array(e); off=float(np.mean(y-x))
print(f'CT energy vs configuration blocks: {len(y)} states, offset {off:.0f} meV, held-out rms {np.sqrt(np.mean(e**2)):.0f}, max {np.abs(e).max():.0f} meV')
json.dump(dict(offset=off,eps=float(np.abs(e).max()),rms=float(np.sqrt(np.mean(e**2)))),open('/home/user/cheap/ct_model_v2.json','w'))
