# Y6 film: full raw data

The complete raw output of the autonomous CEPS run on the 4,000-molecule Y6 film
(Unity job 3622342: 48 film-pair and 152 film-molecule TDDFT calculations, CAM-B3LYP
omega = 0.10 / 6-31G / TDA, GPU4PySCF) is one archive of about 4.3 GB,
`y6_results_20261224.zip`.

It is too large for files in a Git repository (GitHub limit 100 MB per file), so it is attached to
the GitHub release of this repository as split parts (GitHub allows up to 2 GB per release asset):

    y6_results_20261224.zip.001, .002, .003

Join and unpack:

    cat y6_results_20261224.zip.0* > y6_results_20261224.zip
    unzip y6_results_20261224.zip

Checksum (SHA-256 of the joined zip): see `SHA256SUMS` in the release.

Every number of the paper uses the processed extract of this archive, which is in the
repository: `paper/y6/results/unity_extract/film_pair_blocks_mc.json` (diabatic pair blocks with
multi-channel CT) and `film_monomers_full.json` (film-molecule TDDFT and charges). The extract
was made with `paper/y6/unity/extract_results.py`.

The film structure is in `paper/y6/results/film_md_v2` (five 1 ps frames, coordinates in
Angstrom, with box) and `paper/y6/unity/inputs/film_mols.json`.
