import sys, json, numpy as np
sys.path.insert(0,'/home/user/y6off')
import settings as S
from y6ceps import film as FM
D=np.load('/home/user/y6off/y6ceps/model/film4_feats.npz',allow_pickle=True)
FILM=dict(F=D['F'],keys=D['keys'],pairs=D['pairs'],Cw=D['Cw'],imgs=D['imgs'],tw=np.load('/home/user/y6off/y6ceps/model/film4_twist.npy'))
P=FILM['pairs']
U='/home/user/y6off/unity/processed/'
MONO={int(k):v for k,v in json.load(open(U+'film_monomers.json')).items()}
BL={int(k):v for k,v in json.load(open(U+'film_pair_blocks.json')).items()}
BLOCKS={k:dict(H=np.array([[np.nan if x is None else x for x in r] for r in v['H']]),cap=v['cap']) for k,v in BL.items()}
MC=json.load(open(U+'model_check.json'))
