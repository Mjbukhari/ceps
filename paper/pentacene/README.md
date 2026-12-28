# CEPS on Packwood's amorphous pentacene film (21 Dec 2026)
Truth: his CAM-B3LYP/6-311+G(2d,p) data, 800 sites (w_avg -/+ dw/2) and 4,927 couplings (= all pairs with C-C < 5.0 A, periodic box 66.92 A).
Cheap model: wB97X/6-31G TDA pentacene (ref_pentacene.npz), Mulliken transition charges on the rigid fit of each molecule, J = c*Jc fitted on 24 random pairs; error bar = largest leave-one-out error. Sites exact.
Scripts: collect/canon (geometry, atom matching), truth.py, refmono.py, desc2.py, signs.py + gauge.py (sign consistency), model.py, loop.py (CEPS loop, 3 lowest states), summ.py, full.py, farJ.py.
Results: run_jc_24_{0..9}.json (scaled Jc, 10 training draws), run_paper_24_{0..4}.json (paper J model with overlap products), run_jc_12_{0..2}.json; batch.log.
Local inputs not copied (unpacked dimers were in /tmp on the cloud machine).
