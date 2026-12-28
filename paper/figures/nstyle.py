import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np
mpl.rcParams.update({
 'text.usetex':True,'font.family':'sans-serif',
 'text.latex.preamble':r'\usepackage[T1]{fontenc}\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}\usepackage{amsmath}\usepackage{xcolor}\usepackage{sansmath}\sansmath',
 'font.size':7,'axes.labelsize':7,'axes.titlesize':7,'xtick.labelsize':6.5,'ytick.labelsize':6.5,'legend.fontsize':6,'legend.frameon':False,
 'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.minor.width':0.4,'ytick.minor.width':0.4,
 'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.minor.size':1.5,'ytick.minor.size':1.5,'xtick.direction':'out','ytick.direction':'out',
 'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.0,'lines.markersize':3,'savefig.dpi':600,'pdf.fonttype':42})
# palette (calm, colour-blind safe)
BLUE='#3B6FA8'; ORANGE='#D9822B'; RED='#B03A2E'; GREEN='#3C8D6E'; PURPLE='#6E5A9E'; GREY='#8C96A0'; LGREY='#C9CFD5'; DARK='#2B2B2B'
W1=89/25.4; W2=183/25.4   # Nature widths (in)
def plabel(ax,s,x=-0.2,y=1.02): ax.text(x,y,r'\textbf{%s}'%s,transform=ax.transAxes,fontsize=8,va='bottom',ha='left')
OUT='/mnt/project-files/excitons-rewrite/figures_ncs'
def save(fig,name):
    fig.savefig(f'{OUT}/{name}.pdf',bbox_inches='tight',pad_inches=0.02); fig.savefig(f'{OUT}/{name}.png',bbox_inches='tight',pad_inches=0.02,dpi=300)
