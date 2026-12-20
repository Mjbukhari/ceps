"""TeraChem reader (not yet implemented).

Planned: read TeraChem dimer CIS/TDDFT output with its diabatization and return a pair
block in the CEPS basis ``[LE_A..., LE_B..., CT_AB, CT_BA]`` in meV. Aggregate
Hamiltonians already exported in the format of Ren, Chen and Liu (which were computed
with TeraChem) can be read today with :mod:`ceps.io.ren`.

TeraChem is commercial, so this reader will be written and tested against sample outputs.
Please send one monomer and one dimer output (with inputs) or open an issue.
"""


def read_pair_block(*args, **kwargs):
    raise NotImplementedError(
        "The TeraChem reader is not implemented yet: it needs sample TeraChem outputs to be "
        "written and tested. Aggregates in the Ren/Chen/Liu CSV format can be read with "
        "ceps.io.ren.")
