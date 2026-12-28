import sys; sys.path.insert(0,'/home/user/work/code')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
plt.rcParams.update({'text.usetex':True,'font.family':'serif','text.latex.preamble':r'\usepackage{amsmath}\usepackage{lmodern}\usepackage[T1]{fontenc}'})
P=[
(1,'Workflow',r'Ren et al., JPCL 2025, Fig.~1 (Training $|$ Predicting flow chart)',['ren_fig1'],
 [r'Two shaded panels side by side, as in Ren: \textbf{Training} and \textbf{Certified prediction}.',
  r'Training: blend pair icons $\to$ TDDFT ($\omega$B97X/6-31G) $\to$ 24 reference pair blocks $\to$ $\Delta$-model and element error bars $\varepsilon_{ij}$.',
  r'Certified prediction: film structure $\to$ split into 341 pairs $\to$ predicted pair blocks $\to$ film $\hat H$ $\to$ certificate $\eta_P$ $\to$ recompute top pairs (loop).',
  r'Small rendered molecules from your coordinates as icons; boxed steps with block arrows.'],'data: geometries and counts from your zips'),
(2,'What the certificate does',r'Hafizi et al., JCTC 2023, Fig.~1 (energy-ladder schematic: Reference / AOM / ML / $\Delta$-ML)',['haf_fig1'],
 [r'Schematic energy ladder of the three lowest states: reference level (dashed, unknown), cheap model, and the certified window $\lambda_k(\hat H)\pm b_k$.',
  r'Each window drawn as stacked segments, one per pair, sized by $\eta_P$; a few recomputed pairs remove the largest segments and the window narrows.',
  r'Answers the professor in one picture: the window comes from $\hat H$ and the error bars, never from the reference $H$.'],'schematic (no data plotted)'),
(3,'Hamiltonian structure',r'Ren et al., Fig.~2 (coloured matrix, legend by network) and Canola et al., JCP 2021, Fig.~3 (mH matrix with pair superscripts)',['ren_fig2','can_fig3'],
 [r'(a) One pair block $\langle\Psi|$ by $|\Psi\rangle$, each element coloured by the descriptor model that predicts it ($\varepsilon$, $J$, $V^{e}$, $V^{h}$, $E_{\rm CT}$), legend box as in Ren.',
  r'(b) A three-molecule piece of the blend Hamiltonian: every element labelled with the pair it comes from (superscript, as in Canola); TDDFT blocks and model blocks in two colours, zeros in grey.'],'data: element structure of your 6$\times$6 blocks and the blend pair list'),
(4,'Systems',r'Canola et al., Figs.~2 and 4 (rendered stacks, distance arrows, labelled dimers)',['can_fig2','can_fig4'],
 [r'(a) The 100-molecule herringbone blend rendered from your coordinates (pentacene and tetracene), training and blind pairs marked.',
  r'(b) A close P--P and a close P--T contact with nearest-atom and centre-of-mass distances drawn as arrows, labelled like D1$_{ab}$ in Canola.',
  r'(c) A perylene tetramer from the reference data with its six pairs labelled.'],'data: your geometries and the perylene tetramer coordinates'),
(5,'TDDFT elements against descriptors',r'Hafizi et al., Figs.~2 and 5b ($H_{ab}$ vs $\bar S_{ab}$ scatter coloured by cluster, molecule inset)',['haf_fig2','haf_fig5'],
 [r'(a) LE--CT coupling against frontier overlap $S_{ll}$, $S_{hh}$; (b) $J$ against transition-charge $J^c$; (c) CT energy against $V_q$.',
  r'All 27 TDDFT pairs, coloured P--P, P--T, T--T, with a small structure inset, dashed guide line.'],'data: your 27 TDDFT pair blocks and the descriptors computed on your geometries'),
(6,'Accuracy of the cheap model',r'Cignoni et al., JCTC 2023, Figs.~4 and 7 (parity, dashed diagonal, MAE and $r^2$ box)',['cig_fig4','cig_fig7'],
 [r'Four parity panels: $J$, LE--CT couplings, CT energies, site energies; leave-one-out points and the three blind pairs as a second marker; MAE and $r^2$ in a corner box.'],
 r'needs your model predictions; otherwise my rebuild, whose MAEs differ slightly from yours'),
(7,'Certificate against distance on the blend',r'Hafizi et al., Fig.~4 (error vs training size, several methods, stacked panels) and Ren et al., Fig.~6 (curves with shaded bands)',['haf_fig4','ren_fig6'],
 [r'Certified bound on the three lowest states against the number of recomputed pairs, for the certificate, nearest-atom, centre-of-mass and random (shaded band over 50 orders).',
  r'Two stacked panels sharing the $x$ axis: worst-case bound and 95\% band.'],r'needs your certificate run outputs; otherwise my rebuild'),
(8,'Which pairs matter',r'Cignoni et al., Fig.~9 (per-residue effect: target against prediction)',['cig_fig9'],
 [r'(a) Certificate $\eta_P$ against the true effect of each pair on 500 perylene tetramers (reference blocks known).',
  r'(b) Strip plot of the true effect for the pair ranked 1st to 6th by the certificate and by distance.'],r'data: the perylene zip; error bars taken from the network\'s dimer test file in the same zip'),
(9,'Refining a published network',r'Ren et al., Fig.~4 (per-state error across dimer, trimer, tetramer; perylene and tetracene)',['ren_fig4'],
 [r'Error of the four lowest states for dimers, trimers and tetramers of perylene and tetracene, as in Ren, plus the tetramer error after two certified replacements.',
  r'The tetracene tetramer prediction file in your zip is broken, so that one panel needs a good copy.'],'data: both oos zips'),
(10,'Cost',r'Ren et al., Table~2 timings, drawn as bars as in Hafizi et al.\ (computational cost)',[],
 [r'TDDFT hours per pair from your blend timings (1.6 to 3.9 h), and the pair calculations each ranking needs to reach the same bound, log scale.'],'data: timings in your zips and the paper\'s tables'),
]
def wrap(t,n=118):
    toks=[];cur='';inm=False
    for ch in t:
        cur+=ch
        if ch=='$': inm=not inm
        if ch==' ' and not inm: toks.append(cur); cur=''
    toks.append(cur)
    lines=[''];
    for w in toks:
        if len(lines[-1])+len(w)>n: lines.append('')
        lines[-1]+=w
    return [l.strip() for l in lines]
with PdfPages('/home/user/work/newfigs/figure_plan.pdf') as pdf:
    for n,t,ref,crops,lines,data in P:
        fig=plt.figure(figsize=(8.27,5.6))
        fig.text(0.05,0.95,r'\textbf{Our Figure %d: %s}'%(n,t),fontsize=13,va='top')
        fig.text(0.05,0.905,r'modelled on '+ref,fontsize=9.5,va='top',color='#1F4E79')
        if crops:
            w=0.9/len(crops)
            for k,c in enumerate(crops):
                a=fig.add_axes([0.05+k*w,0.38,w-0.02,0.48]); a.imshow(Image.open(f'/tmp/refcrop/{c}.png')); a.axis('off')
        y=0.33 if crops else 0.8
        for l in lines:
            for m,ll in enumerate(wrap(l)):
                fig.text(0.06 if m==0 else 0.075,y,(r'\textbullet\ ' if m==0 else '')+ll,fontsize=8.6,va='top'); y-=0.034
            y-=0.012
        fig.text(0.06,max(y-0.01,0.03),r'\textit{'+data+'}',fontsize=8.4,va='top',color='#B03A2E')
        pdf.savefig(fig); plt.close(fig)
print('ok')
