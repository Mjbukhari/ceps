from load import *
import pickle, json
caps={'CT energy':662.,'neighbour shift':198.,'coupling J':62.,'LE-CT':145.,'S1-S2 mixing':72.,'CT-CT':4.,'site energy':527.}
blocks=BLOCKS
import sys
if len(sys.argv)>1:   # multi-channel blocks
    blocks={int(k):v for k,v in json.load(open(sys.argv[1])).items()}
    for v in blocks.values(): v['H']=np.array(v['H'],float)
Hd=FM.build(FILM,{m:dict(E=v['E']) for m,v in MONO.items()},blocks,S)
out,V=FM.certify_dominant_tail(Hd,3,caps,1e-3,measured_site_mols=list(MONO))
for o in out:
    print('state %d E %.0f window %.0f first-order %.0f CT %.2f mol %d, unmeasured dominant elements: %d'%(o['state'],o['E_meV'],o['window_meV'],o['first_order_meV'],o['ct_weight'],o['top_molecule'],o['n_dominant_unmeasured']))
    print('   ',o['dominant_unmeasured'][:6])
