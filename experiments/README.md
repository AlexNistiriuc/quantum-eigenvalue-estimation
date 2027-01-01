# Thesis experiments

Scripts behind the results of sections 4.11, 4.12 and 4.13 of the thesis.
They use the functions of `qpe/qpe_code` and need this folder in the root of the repository.

    python experiments/run_all.py

It takes about five minutes. Seeds are fixed, so the numbers are always the same.
The reference results are in `reference_results/`, computed on commit bbf99a4 (branch `qpe/fixes`).

| Script | Thesis section |
|---|---|
| `e1_eigenstates.py` | 4.11.1 Single eigenstates |
| `e2_resolution.py` | 4.11.2 Energy resolution |
| `e345.py` | 4.11.3 Superpositions, 4.11.4 Aliasing, 4.11.5 Reading the energy |
| `e6_10.py` | 4.12.2 to 4.12.7, all the tests on H2 |
| `e11.py`, `e11b.py` | 4.13 Scaling, H2 and LiH |
| `common.py`, `h2.py` | Shared setup |
