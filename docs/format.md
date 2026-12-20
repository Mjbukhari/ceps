# The CEPS Hamiltonian format

A CEPS file stores the LE/CT exciton Hamiltonian of an aggregate as pair blocks with
element error bars. It is written and read by `PairHamiltonian.save` / `PairHamiltonian.load`
as a compressed NumPy archive (`.npz`) or an HDF5 file (`.h5`); both hold the same datasets.

## Conventions
- Energies in **meV**, distances in **Angstrom**.
- Sites are numbered `0 .. n_sites-1`; every site has `n_le` LE states.
- A pair `(i, j)` is stored with `i < j`. Its block has dimension `d = 2 n_le + 2` and the basis

  `[LE_i(1) .. LE_i(n_le), LE_j(1) .. LE_j(n_le), CT_ij, CT_ji]`

  where `CT_ij` is HOMO_i -> LUMO_j, the configuration i+ j- (hole on i, electron on j).
- The LE diagonal of a pair block is the full LE energy of that molecule in the dimer
  (monomer energy + the shift caused by its partner), as a dimer calculation returns it.

## Datasets
| name | shape | meaning |
|---|---|---|
| `species` | (n_sites,) str | molecule type of each site |
| `le_energies` | (n_sites, n_le) | isolated-monomer LE energies |
| `pairs` | (n_pairs, 2) int | the pairs `(i, j)`, `i < j` |
| `blocks` | (n_pairs, d, d) | symmetric pair blocks |
| `errors` | (n_pairs, d, d) | worst-case element error bars (0 for computed blocks) |
| `scales` | (n_pairs, d, d) | statistical element scales, e.g. LOO RMS (0 for computed) |
| `computed` | (n_pairs,) bool | block from a reference calculation |
| `pair_d_com`, `pair_d_atom` | (n_pairs,) | centre-of-mass and nearest-atom distance (optional) |
| `atom_xyz`, `atom_site`, `atom_symbol` | (n_atoms, 3), (n_atoms,), (n_atoms,) | geometry (optional) |
| `ct_couplings` | (n, 3) | inter-pair CT-CT couplings `(row, col, value)` in global CT numbering (optional) |
| `le_couplings` | (n, 7) | long-range LE-LE couplings between molecules outside the pair list, `(site_i, site_j, state_k, state_l, value, error, scale)` (optional) |
| `meta` | JSON string (npz) / attribute (h5) | provenance; also records `format`, `format_version`, units and block basis |

## Assembly
The global basis is all LE states (site-major: `site * n_le + k`) followed by the two CT
configurations of every pair in `pairs` order (`CT_ij`, then `CT_ji`). The full Hamiltonian is

- LE block: `le_energies` on the diagonal plus, for every pair containing the site, the
  two-body shift `block[LE_i, LE_i] - diag(le_energies[i])` (this includes the LE(1)-LE(2)
  coupling on one molecule);
- every element that couples i with j, and the CT block of the pair, copied from the block;
- CT configurations of different pairs uncoupled unless listed in `ct_couplings`.
- LE states of molecules outside the pair list couple through `le_couplings`; their error bars add a fixed
  term to the certificate that no pair recomputation removes.

This is the assembly of the paper. `PairHamiltonian.assemble()` returns it as a dense matrix.

## Converting other data
- Raw pair calculations of the paper's code (`pair_iiii_jjjj.npz`, Hartree):
  `ceps.io.pyscf_dimer.read_pair_npz(path)` returns the block in meV.
- New PySCF calculations: `ceps.io.pyscf_dimer.pair_block(monoA, monoB)`.
- Ren, Chen and Liu CSV files: `ceps.io.ren.read_aggregates(dir, prefix).to_pair_hamiltonian(conf)`.
- Anything else: build the arrays above and call `PairHamiltonian(...)`.
