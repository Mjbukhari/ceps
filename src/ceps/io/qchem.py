"""Q-Chem reader (not yet implemented).

Planned: read a Q-Chem dimer TDDFT/TDA output (or FCD/Boys/projection-diabatization
output) and the two monomer outputs, and return a pair block in the CEPS basis
``[LE_A..., LE_B..., CT_AB, CT_BA]`` in meV, as :func:`ceps.io.pyscf_dimer.pair_block`
does for PySCF.

Q-Chem is commercial and its output layout depends on version and keywords, so this reader
will be written and tested against sample outputs. If you use Q-Chem, please send one
monomer output and one dimer output (with the input files) or open an issue.
"""


def read_pair_block(*args, **kwargs):
    raise NotImplementedError(
        "The Q-Chem reader is not implemented yet: it needs sample Q-Chem monomer and dimer "
        "outputs to be written and tested. Use ceps.io.pyscf_dimer, or build the 6x6 block "
        "yourself and store it with ceps.PairHamiltonian.")
