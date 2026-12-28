import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np
from matplotlib import font_manager as fm
for f in ['/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf','/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf','/usr/share/fonts/opentype/urw-base35/NimbusSans-Italic.otf']:
    try: fm.fontManager.addfont(f)
    except Exception: pass
mpl.rcParams.update({
 'text.usetex':True,'font.family':'serif','font.serif':['Computer Modern Roman'],
 'text.latex.preamble':r'\usepackage{amsmath}\usepackage{amssymb}\usepackage{lmodern}\usepackage[T1]{fontenc}',
 'font.size':8,'axes.labelsize':8,'axes.titlesize':8,
 'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'legend.frameon':False,
 'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6,
 'xtick.major.size':3,'ytick.major.size':3,'xtick.direction':'in','ytick.direction':'in',
 'xtick.top':True,'ytick.right':True,'lines.linewidth':1.2,'lines.markersize':4,
 'savefig.dpi':600,'pdf.fonttype':42})
# one palette for the whole paper
PEN='#3B6FA8'; TET='#D9922E'; PER='#6E5A9E'
CERT='#B03A2E'; NEAR='#5F6B78'; COM='#3C8D6E'; RAND='#B0B0B0'; BEST='#222222'
TDDFT='#3C8D6E'; MODEL='#9AA7B4'; MONO='#F2C14E'; ZERO='#FFFFFF'
HOLE='#C0392B'; ELEC='#2F5DA8'
SC2=3.42; SC1=6.9   # ACS widths (inches): single, double column
def label(ax,s,x=-0.16,y=1.04):
    ax.text(x,y,f'({s})',transform=ax.transAxes,fontsize=9,va='bottom',ha='left')
def save(fig,name):
    fig.savefig(f'/home/user/work/newfigs/{name}.pdf',bbox_inches='tight',pad_inches=0.02)
    fig.savefig(f'/home/user/work/newfigs/{name}.png',bbox_inches='tight',pad_inches=0.02,dpi=300)
def shade(c,f):
    c=np.array(mpl.colors.to_rgb(c)); return tuple(np.clip(c*f+(1-f)*np.array([1,1,1])*(0 if f>1 else 1)*0,0,1)) if False else tuple(np.clip(c*(0.55+0.45*f)+(1-f)*0.25,0,1))
