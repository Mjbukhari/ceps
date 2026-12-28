import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np
mpl.rcParams.update({
 'text.usetex':True,'font.family':'sans-serif',
 'text.latex.preamble':r'\usepackage[T1]{fontenc}\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}\usepackage{amsmath}\usepackage{xcolor}\usepackage{sansmath}\sansmath',
 'font.size':6.5,'axes.labelsize':6.5,'axes.titlesize':6.5,'xtick.labelsize':6,'ytick.labelsize':6,'legend.fontsize':5.8,'legend.frameon':False,
 'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.minor.width':0.35,'ytick.minor.width':0.35,
 'xtick.major.size':2.2,'ytick.major.size':2.2,'xtick.minor.size':1.3,'ytick.minor.size':1.3,'xtick.direction':'out','ytick.direction':'out',
 'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.0,'savefig.dpi':600,'pdf.fonttype':42,'legend.handlelength':1.4})
BLUE='#2C4F8C'; SKY='#7FA7D6'; CRIM='#A4243B'; TEAL='#1B8A8F'; SAFF='#E3A33B'; PURP='#6C4F9E'; GREY='#7D8590'; LG='#D5D9DE'; DARK='#1E1E1E'
W1=89/25.4; W2=183/25.4
OUT='/mnt/project-files/excitons-rewrite/figures_ncs'
def lab(ax,s,x=-0.18,y=1.0): ax.text(x,y,r'\textbf{%s}'%s,transform=ax.transAxes,fontsize=8,va='bottom',ha='left')
def save(fig,name):
    fig.savefig(f'{OUT}/{name}.pdf',bbox_inches='tight',pad_inches=0.03); fig.savefig(f'{OUT}/{name}.png',bbox_inches='tight',pad_inches=0.03,dpi=600)
