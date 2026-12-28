import sys; sys.path.insert(0,'/home/user/work/code')
from style import *
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch
fig=plt.figure(figsize=(SC1,2.6))
A=fig.add_axes([0,0,1,1]); A.set_xlim(0,100); A.set_ylim(0,40); A.axis('off')
shares=np.array([9,6,4.5,3,2.2,1.8]+[0.9]*14)   # schematic pair shares, largest first
cols=['#B03A2E','#C9584C','#D9786E','#E59A92','#EDB8B2','#F3D2CE']+['#CFD5DB']*14
yref=19.0; ypred=21.5
A.plot([3,97],[yref,yref],color='#222',lw=0.9,ls=(0,(4,2)))
A.text(31,yref-0.8,r'reference $\lambda_k(H)$'+'\n'+r'(never computed)',fontsize=6.6,va='top',ha='center')
xs=[14,44,74]; titles=[r'cheap model $\hat H$',r'2 pairs recomputed',r'6 pairs recomputed']
removed=[0,2,6]
for x,t,rm in zip(xs,titles,removed):
    sh=shares[rm:]; cl=cols[rm:]; b=sh.sum()
    pred=yref+(ypred-yref)*b/shares.sum()
    y=pred-b/2*0.6
    for s,c in zip(sh,cl):
        A.add_patch(Rectangle((x-5,y),10,s*0.6,fc=c,ec='white',lw=0.4)); y+=s*0.6
    A.plot([x-7,x+7],[pred,pred],color=BEST,lw=1.4)
    A.annotate('',xy=(x+8.5,pred+b/2*0.6),xytext=(x+8.5,pred-b/2*0.6),arrowprops=dict(arrowstyle='<->',lw=0.7,color='#333',shrinkA=0,shrinkB=0))
    A.text(x+9.6,pred,r'$2b_k$',fontsize=7,va='center')
    A.text(x,37.5,t,ha='center',fontsize=7.5)
    A.text(x-8.3,pred,r'$\lambda_k(\hat H)$',fontsize=6.5,ha='right',va='center')
for x0,x1,n in [(25,35,'2'),(55,65,'4 more')]:
    A.add_patch(FancyArrowPatch((x0,30),(x1,30),arrowstyle='simple,head_length=6,head_width=7,tail_width=3',fc='white',ec='#333',lw=0.6,mutation_scale=1))
    A.text((x0+x1)/2,32.3,r'TDDFT for the'+'\n'+r'%s largest $\eta_P$'%n,ha='center',fontsize=6.2,va='bottom')
# legend
A.add_patch(Rectangle((84.5,6),3,2.2,fc='#B03A2E',ec='none')); A.text(88.3,7.1,r'pair with largest $\eta_P$',fontsize=6.2,va='center')
A.add_patch(Rectangle((84.5,2.6),3,2.2,fc='#CFD5DB',ec='none')); A.text(88.3,3.7,r'many small pairs',fontsize=6.2,va='center')
A.text(3,3.0,r"each segment is one pair's share $\eta_P$ of the error bar; all of it comes from $\hat H$ and the element error bars $\varepsilon_{ij}$",fontsize=6.4)
save(fig,'fig2_ladder')
