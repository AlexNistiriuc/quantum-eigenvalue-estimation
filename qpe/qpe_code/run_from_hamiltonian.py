#!/usr/bin/env python3
# Notation (thesis): m control qubits = --n, t target qubits, tau = --t.
from pathlib import Path

import argparse
import os
import time

import numpy as np

try:
    from .io_utils import load_matrix_spec, build_unitary_from_hamiltonian
    from .matrix_utils import eigendecompose
    from .qpe_runner import run_qpe, POWER_MODES
    from .qpe_graph import plot
    from . import phase_utils as pu
except ImportError:
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from qpe.qpe_code.io_utils import load_matrix_spec, build_unitary_from_hamiltonian
    from qpe.qpe_code.matrix_utils import eigendecompose
    from qpe.qpe_code.qpe_runner import run_qpe, POWER_MODES
    from qpe.qpe_code.qpe_graph import plot
    from qpe.qpe_code import phase_utils as pu


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "molecules" / "Hamiltonian_8x8_example.json"


def _ensure_repo_root_cwd():
    os.chdir(REPO_ROOT)


def is_power_of_two(n):
    return (n & (n - 1) == 0) and n > 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run QPE from a Hamiltonian JSON file.")
    parser.add_argument('hamiltonian', nargs='?', default=None,
                        help='Path to the Hamiltonian JSON (default: molecules/Hamiltonian_8x8_example.json).')
    parser.add_argument('--n', type=int, default=4, help='Number of phase (ancilla) qubits.')
    parser.add_argument('--shots', type=int, default=1024, help='Number of shots (measurements).')
    parser.add_argument('--evec-index', type=int, default=None,
                        help='Run QPE on the k-th eigenvector of H (eigenvalues sorted ascending). Default 0.')
    parser.add_argument('--run-all-eigenstates', default=False, action='store_true',
                        help='Run QPE for every eigenstate of H (one JSON with one entry per eigenstate).')
    parser.add_argument('--psi-coefs', type=str, default=None,
                        help='Complex coefficients of psi on the eigenvectors listed in --psi-eig (e.g. "1,0.5").')
    parser.add_argument('--psi-eig', type=str, default=None,
                        help='Eigenvector indices used with --psi-coefs (e.g. "0,3").')
    parser.add_argument('--t', type=float, default=0.6, help='Evolution time tau (overrides the JSON value).')
    parser.add_argument('--hbar', type=float, default=1, help='Reduced Planck constant (overrides the JSON value).')
    parser.add_argument('--peak-window', type=int, default=2,
                        help='Points per side around the peak used by the neighbour mean and the fit.')
    parser.add_argument('--seed', type=int, default=None, help='Seed for transpilation and simulation.')
    parser.add_argument('--power-mode', choices=POWER_MODES, default='matrix',
                        help='"matrix": one controlled U^(2^k) per control qubit; "repeat": 2^k controlled U gates.')
    return parser.parse_args(argv)


def select_state(args, V):
    """Initial state from --psi-coefs/--psi-eig or --evec-index (default 0)."""
    combo = args.psi_coefs is not None or args.psi_eig is not None
    if combo and args.evec_index is not None:
        raise SystemExit("error: use either --psi-coefs/--psi-eig or --evec-index, not both.")
    if combo:
        if args.psi_coefs is None or args.psi_eig is None:
            raise SystemExit("error: --psi-coefs and --psi-eig must be given together.")
        coefs = pu.parse_csv_complex(args.psi_coefs)
        idxs = pu.parse_csv_ints(args.psi_eig)
        psi = pu.psi_from_eigenvectors(coefs, idxs, V)
        return psi, "superposition " + pu.describe_combination(coefs, [f"v{j}" for j in idxs])
    k = 0 if args.evec_index is None else args.evec_index
    if not 0 <= k < V.shape[1]:
        raise SystemExit(f"error: --evec-index must be between 0 and {V.shape[1] - 1}.")
    return V[:, k].astype(np.complex128), f"eigenvector v{k}"


def main(argv=None):
    _ensure_repo_root_cwd()
    args = parse_args(argv)
    path = Path(args.hamiltonian).resolve() if args.hamiltonian else DEFAULT_INPUT
    if not path.exists():
        raise FileNotFoundError(f"Hamiltonian JSON not found: {path}")

    results_root = REPO_ROOT / "qpe" / "qpe_results" / path.stem
    results_root.mkdir(parents=True, exist_ok=True)
    # one unique base name for log, JSON and PNGs of this run (safe with parallel runs)
    stem, main_log = pu.reserve_run_stem(results_root)
    json_path = results_root / f"{stem}_run.json"
    t_start = time.time()

    with pu.tee_output(main_log, "w"):
        print(f"Loading matrix specification from: {path}")
        spec = load_matrix_spec(path)
        if spec.get('kind') != 'hamiltonian':
            raise SystemExit("error: this script needs a JSON with 'H' (Hamiltonian); energies are undefined for a bare 'U'.")
        spec['t'] = float(args.t)
        spec['hbar'] = float(args.hbar)
        tau, hbar = spec['t'], spec['hbar']
        H = spec['H']
        U = build_unitary_from_hamiltonian(H, tau, hbar)
        dim = spec['dim']
        if not is_power_of_two(dim):
            raise ValueError(f"Dimension {dim} is not a power of two. QPE circuit expects 2^m dimension.")

        n = args.n
        N = 2 ** n
        t_qubits = int(np.log2(dim))
        print(f"System qubits (t): {t_qubits} (dim={dim})")
        print(f"Phase qubits (m): {n}   N = 2^m = {N}")
        print(f"tau = {tau}   hbar = {hbar}   shots = {args.shots}   seed = {args.seed}   power mode = {args.power_mode}")

        # eigenpairs (sorted ascending by eigh)
        E, V = eigendecompose(H)
        E = np.real(E)
        phis = pu.energy_to_phase(E, tau, hbar)

        # h_I = Tr(H)/dim, L from the Pauli decomposition of H
        h_I = float(np.real(np.trace(H))) / dim
        L = pu.pauli_lambda(pu.pauli_terms_from_matrix(H))
        alias = pu.aliasing_check(E, tau, h_I, L, hbar)
        print()
        pu.print_aliasing(alias, tau)

        print("\nEigenvalues E_j and phases phi_j = (-E_j tau)/(2 pi hbar) mod 1:")
        for j, (Ej, phj) in enumerate(zip(E, phis)):
            print(f"  j={j}: E = {Ej:.6f}   phi = {pu.fmt_phase(phj)}   l expected = {pu.expected_l(Ej, tau, N, hbar):.2f}")

        print("\nConsistency check: ||U v_j - exp(-i E_j tau / hbar) v_j|| (should be ~0)")
        for j in range(len(E)):
            resid = np.linalg.norm(U @ V[:, j] - np.exp(-1j * tau * E[j] / hbar) * V[:, j])
            print(f"  j={j:2d}: resid={resid:.3e}")

        record = pu.base_record(system=path.stem, m=n, t_qubits=t_qubits, tau=tau, hbar=hbar, shots=args.shots,
                                seed=args.seed, power_mode=args.power_mode,
                                trotter={"used": False, "steps": None}, aliasing=alias, nuc_energy=None)
        record["input_file"] = str(path)

        def one_run(psi, description, png_name, seed):
            levels = pu.eigen_levels(E, V, psi)
            print(f"\nInitial state: {description}")
            pu.print_levels(levels)
            t0 = time.time()
            counts, circuit = run_qpe(psi, U, n=n, shots=args.shots, power_mode=args.power_mode, seed=seed)
            elapsed = time.time() - t0
            counts_arr = pu.counts_to_array(counts, n)
            weights = np.abs(V.conj().T @ psi) ** 2
            theory, ref, est = pu.analyse_run(counts_arr, tau, hbar, h_I, phis, weights, levels,
                                              window=args.peak_window)
            pu.print_estimates(est, ref=ref, theory=theory)
            print(f"QPE time: {elapsed:.3f} s   applications of U(tau): {2 ** n - 1}")
            output_file = results_root / png_name
            plot(counts_arr, best_k=est["peak_l"], n=n, shots=args.shots, output_dir=str(output_file),
                 energy=est["peak"]["energy"])
            entry = pu.run_entry(counts_arr, theory, est, ref, None, n, elapsed)
            entry["initial_state"] = pu.state_record(description, psi, levels)
            entry["plot"] = str(output_file)
            entry["seed"] = seed
            return entry, circuit

        if args.run_all_eigenstates:
            if args.psi_coefs or args.psi_eig or args.evec_index is not None:
                print("NOTE: --run-all-eigenstates ignores --psi-coefs/--psi-eig/--evec-index.")
            record["eigenstates"] = []
            for k in range(dim):
                print(f"\n=== Eigenstate {k} run ===")
                # with --seed S the k-th eigenstate uses S + k
                entry, _ = one_run(V[:, k].astype(np.complex128), f"eigenvector v{k}",
                                   f"{stem}_eigenstate_{k}.png", pu.eigenstate_seed(args.seed, k))
                entry["eigenstate_index"] = k
                record["eigenstates"].append(entry)
        else:
            psi, description = select_state(args, V)
            print("\n=== Single run ===")
            entry, circuit = one_run(psi, description, f"{stem}_single_run.png", args.seed)
            record["run"] = entry
            if circuit.size() <= 40:
                print(circuit.draw(fold=80, output='text'))
            else:
                print(f"Circuit: {circuit.num_qubits} qubits, ops {dict(circuit.count_ops())} (too large to draw)")

        record["total_time_s"] = time.time() - t_start
        pu.save_record(json_path, record)
        print(f"\nLog: {main_log}")
        print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
