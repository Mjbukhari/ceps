import sys; sys.path.insert(0,'/home/user/work/code')
from style import *; from render import *
import matplotlib.pyplot as plt, numpy as np, h5py, json
h=h5py.File('/tmp/oos/oos-perylene/oPrTet.h5','r'); X=h['coordinates'][:]*10
tj=json.loads(h['topology'][0].decode()); el=np.array([a['element'] for ch in tj['chains'] for r in ch['residues'] for a in r['atoms']])
d=np.load('/tmp/oPrTet_parsed_al.npz'); P,T,labs=d['P'],d['T'],[str(x) for x in d['labs']]
fig=plt.figure(figsize=(SC1,2.45))
gs=fig.add_gridspec(1,3,width_ratios=[1.0,1.25,1.15],wspace=0.62)
ax=fig.add_subplot(gs[0])
c=294; Xc=X[c]; nat=32; ms=[]
cols=[PER,'#9C7CC0',PER,'#9C7CC0']
cen=Xc.mean(0)
for m in range(4):
    Y=Xc[m*nat:(m+1)*nat]-cen; e=el[m*nat:(m+1)*nat]
    ms.append(dict(C=Y[e=='C'],H=Y[e=='H'],color=PER))
cm=np.array([(m['C']).mean(0) for m in ms]); st=np.linalg.svd(cm-cm.mean(0))[2][0]
lx=np.linalg.svd(ms[0]['C']-ms[0]['C'].mean(0))[2][0]; lx=lx-st*(lx@st); lx/=np.linalg.norm(lx)
B=np.array([np.cross(lx,st),st,lx]); Rm=rot(0,-12)@B
draw(ax,ms,Rm,rC=0.42,rH=0.22,lw=0.8)
for m in range(4):
    p=(ms[m]['C']@Rm.T).mean(0); ax.text(p[0]-3.6,p[1],str(m+1),fontsize=7,ha='center',va='center',color='#333')
ax.text(0.0,1.0,r'\textbf{(a)}',transform=ax.transAxes,fontsize=9,va='top')
# (b) element error map
axb=fig.add_subplot(gs[1])
E=np.abs(P-T).mean(0)
pretty=[]
for l in labs:
    if 'e(' in l: pretty.append(r'LE$_{%s}$'%l[0])
    else: pretty.append(r'%s$^{%s}$%s$^{%s}$'%(l[0],l[1],l[2],l[3]))
im=axb.imshow(E,cmap='magma_r',vmin=0,vmax=np.percentile(E,98))
axb.set_xticks(range(16)); axb.set_yticks(range(16)); axb.set_xticklabels(pretty,rotation=90,fontsize=5); axb.set_yticklabels(pretty,fontsize=5)
axb.tick_params(length=0,top=False,right=False)
axb.axhline(3.5,color='w',lw=0.8); axb.axvline(3.5,color='w',lw=0.8)
cb=fig.colorbar(im,ax=axb,fraction=0.046,pad=0.03); cb.set_label('mean |error| (meV)',fontsize=6.5); cb.ax.tick_params(labelsize=6)
axb.text(-0.36,1.0,r'\textbf{(b)}',transform=axb.transAxes,fontsize=9,va='top')
# (c) refinement curves from Table (paper)
axc=fig.add_subplot(gs[2])
k=np.arange(7)
cert=[17.83,12.29,7.30,4.15,2.78,1.81,0.97]; near=[17.83,14.46,11.58,7.95,3.78,1.68,0.97]
axc.plot(k,near,'s-',color=NEAR,mfc='white',label='nearest-atom distance')
axc.plot(k,cert,'o-',color=CERT,label='certificate')
axc.fill_between(k,cert,near,where=np.array(near)>=np.array(cert),color=CERT,alpha=0.08,lw=0)
axc.annotate('',xy=(2,7.30),xytext=(2,11.58),arrowprops=dict(arrowstyle='<->',lw=0.7,color='#333'))
axc.annotate(r'37\% lower at $k=2$',xy=(2.05,9.4),xytext=(3.0,14.0),fontsize=6.5,va='center',arrowprops=dict(arrowstyle='-',lw=0.5,color='#333'))
axc.set_xlabel('pair blocks replaced per tetramer, $k$'); axc.set_ylabel('mean lowest-3 error (meV)')
axc.set_xticks(k); axc.set_ylim(0,25); axc.set_yticks([0,5,10,15,20]); axc.set_xlim(-0.3,6.3)
axc.legend(loc='upper right',bbox_to_anchor=(1.0,1.0))
axc.text(-0.42,1.0,r'\textbf{(c)}',transform=axc.transAxes,fontsize=9,va='top')
save(fig,'fig_network')
print('E max',E.max().round(1), 'LE diag', np.diag(E)[:4].round(1))
