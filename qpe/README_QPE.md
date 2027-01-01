# Quantum Phase Estimation (QPE)

This module implements **Quantum Phase Estimation** to estimate the eigenvalues of a Hamiltonian H
through the phases of U(τ) = exp(−i H τ / ħ).

## Notation

| Thesis | Meaning | Name in the code |
|---|---|---|
| m | control (phase) qubits, N = 2^m | `--n` |
| t | target (state) qubits | `m` inside `qpe_runner.py` |
| τ | evolution time | `--t` |
| l | measured integer, φ = l/N | `best_k`, `peak_l` |
| h_I | coefficient of the identity string (Tr(H)/dim for a matrix) | `h_I` |
| L (Λ) | Σ \|h_j\| over the non-identity Pauli strings | `Lambda` |

## How energies are read

- energy → phase: φ = (−E τ / (2π ħ)) mod 1
- phase → energy: with W = 2π ħ / τ, E = h_I + ((−W φ − h_I + W/2) mod W) − W/2,
  i.e. the energy compatible with φ inside the window [h_I − W/2, h_I + W/2).
- **Safe time**: τ < π ħ / L guarantees that the whole spectrum fits in the window (no aliasing).
  Every run prints h_I, L, this limit and the window, warns when τ exceeds the limit, and warns
  again (listing them) when exact eigenvalues really fall outside the window.

Each run reports four estimates, each as phase and energy, with the signed error with respect to
the exact energy of the eigenstate that has the largest weight in ψ:

| Estimate | Definition |
|---|---|
| `peak` | most frequent l. **This is the main result.** |
| `global_mean` | every l converted to energy, then averaged with the counts |
| `neighbour_mean` | mean of (peak + k)/N, k = −w..w (`--peak-window`, default 2), wrapping correctly around 0 and N−1 |
| `fit` | φ maximising Σ counts(l) log(P(l)/Σ_window P) on the same window, with P(l) the ideal QPE distribution |

No estimate is selected using the exact value.

## Scripts

### `run_from_hamiltonian.py`: a Hamiltonian matrix (`"H"` in the JSON)

```bash
# single run on eigenvector v0 (default), m = 5
python -m qpe.qpe_code.run_from_hamiltonian molecules/Hamiltonian_8x8_example.json --n 5 --shots 1024

# one run per eigenstate, reproducible
python -m qpe.qpe_code.run_from_hamiltonian molecules/Hamiltonian_8x8_example.json --run-all-eigenstates --n 5 --shots 10000 --seed 1

# a chosen eigenvector, or a superposition of a few eigenvectors
python -m qpe.qpe_code.run_from_hamiltonian molecules/Hamiltonian_8x8_example.json --n 5 --evec-index 5
python -m qpe.qpe_code.run_from_hamiltonian molecules/Hamiltonian_8x8_example.json --n 4 --psi-coefs 0.5,1 --psi-eig 0,3
```

Initial state: `--psi-coefs` with `--psi-eig` (any number of eigenvectors), otherwise `--evec-index`
(default 0). Passing both is an error.

### `run_from_molecule.py`: a molecule (`"qubit_hamiltonian"` Pauli strings)

```bash
# Hartree-Fock state computed from n_orbs and n_elec (|0101> for H2)
python -m qpe.qpe_code.run_from_molecule molecules/H2_sto-3g_qubit_hamiltonian.json --shots 4096

# higher resolution: longer tau and more control qubits (tau > pi*hbar/L triggers a warning)
python -m qpe.qpe_code.run_from_molecule molecules/H2_sto-3g_qubit_hamiltonian.json --n 7 --t 3.5 --shots 10000 --seed 1

# superposition of basis states, equal coefficients
python -m qpe.qpe_code.run_from_molecule molecules/H2_sto-3g_qubit_hamiltonian.json --psi-bits 0101,1001

# Trotterized U with r = 1 step (reports ||U_T - U||, unitarity and the effective energy)
python -m qpe.qpe_code.run_from_molecule molecules/H2_sto-3g_qubit_hamiltonian.json --use-trotter --trotter-steps 1 --seed 1

# original gate-by-gate controlled powers (slower, same distribution)
python -m qpe.qpe_code.run_from_molecule molecules/H2_sto-3g_qubit_hamiltonian.json --power-mode repeat
```

Initial state, one option at a time: `--hf-bits`, `--evec-index`, `--psi-coefs` with `--psi-eig`,
`--psi-bits` (optionally with `--psi-coefs`). With none of them the Hartree-Fock state is built
with block ordering: qubits 0..n_orbs−1 are spin up, n_orbs..2·n_orbs−1 spin down, qubit 0 is the
rightmost character, and with `n_elec = [na, nb]` qubits 0..na−1 and n_orbs..n_orbs+nb−1 are on.

For molecules both the electronic energy E and the total energy E + `nuc_energy` are printed.

### Full VQE → QPE pipeline

```bash
python main.py --vqe-source molecule --vqe-input H2 --qpe-n 5 --qpe-seed 1
```

Without `--qpe-t`, τ = `--qpe-scale-factor` · π ħ / L (0.95 by default).

## Common options

| Option | Default | Meaning |
|---|---|---|
| `--n` | 4 (matrix), 5 (molecule) | control qubits m |
| `--t` | 0.6 | evolution time τ |
| `--shots` | 1024 | measurements |
| `--seed` | none | seed for transpilation and simulation |
| `--power-mode` | `matrix` | `matrix`: one controlled U^(2^k) per control qubit; `repeat`: 2^k controlled U gates |
| `--peak-window` | 2 | points per side for `neighbour_mean` and `fit` |

Both power modes apply U(τ) 2^m − 1 times in the algorithm; `matrix` only builds the powers
classically, so it simulates much faster.

## Output

Written to `qpe/qpe_results/<input file name>/` (and `results/<name>/<timestamp>/` for `main.py`):

- `<timestamp>_run.log`: everything printed on the terminal
- `<timestamp>_run.json`: settings, commit, warnings, full counts, theoretical P(l), the four
  estimates with errors, reference energy, nuc_energy and total energy, number of U applications, timings.
  With `--run-all-eigenstates` one JSON with one entry per eigenstate.
- PNG histogram: the box shows l of the red bar, φ = l/N and the corresponding energy.
