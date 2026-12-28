# CEPS validation on DIALECT's blend (20 Dec 2026)
Truth: DIALECT FMO-LC-TDDFTB pair blocks for all 341 pairs of his sheet1 blend (2 LE + 2 CT per pair),
signs aligned to his gauge (gauge.py: HOMO/LUMO p-normal coefficients |cos|>=0.998, LE0 transition
charges, CT weight on HOMO->LUMO >=0.986; J sign = Jc sign in 341/341). DIALECT LE1 is a different
state from his LE1, so its sign is fixed against the first molecule of each species.
Site energies are per molecule in DIALECT and kept exact (outside the pair blocks).
Cheap model: his generic2 descriptors (his wB97X/6-31G reference orbitals, his_feats*.py), fitted on his
24 training pairs; worst-case bars = max LOO error, statistical scale = LOO RMS.
Loop: recompute eigenvectors each step, add the pair with the largest eta (sum over 3 lowest states).
Pipeline: his_feats.py -> his_feats2.py -> gauge.py -> ceps_dialect.py (args in each file). results.json has every step.
