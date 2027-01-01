#!/usr/bin/env python3
# Notation (thesis): m control qubits = --n, t target qubits, tau = --t, r = --trotter-steps.
from pathlib import Path

import argparse
import os
import time

import numpy as np
from scipy.linalg import expm

try:
    from .io_utils import load_json
    from .qpe_runner import run_qpe, POWER_MODES
    from .qpe_graph import plot
    from . import phase_utils as pu
except ImportError:
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from qpe.qpe_code.io_utils import load_json
    from qpe.qpe_code.qpe_runner import run_qpe, POWER_MODES
    from qpe.qpe_code.qpe_graph import plot
    from qpe.qpe_code import phase_utils as pu


REPO_ROOT = Path(__file__).resolve().parents[2]


def _ensure_repo_root_cwd():
    os.chdir(REPO_ROOT)


PAULIS = {
    'I': np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128),
    'X': np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    'Y': np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
    'Z': np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


def pauli_string_to_matrix(pstr: str) -> np.ndarray:
    # pstr is like 'IZXI' with length = number of qubits
    mats = [PAULIS[c] for c in pstr]
    op = mats[0]
    for m in mats[1:]:
        op = np.kron(op, m)
    return op


def build_h_from_qubit_hamiltonian(qh_dict):
    # qh_dict: mapping 'IXYZ' -> coeff
    # returns H (dense ndarray)
    if not qh_dict:
        raise ValueError('Empty qubit_hamiltonian')
    any_key = next(iter(qh_dict.keys()))
    n_qubits = len(any_key)
    dim = 2 ** n_qubits
    H = np.zeros((dim, dim), dtype=np.complex128)
    for pstr, coeff in qh_dict.items():
        coeff_c = complex(coeff)
        if len(pstr) != n_qubits:
            raise ValueError(f'Inconsistent Pauli string length: {pstr}')
        P = pauli_string_to_matrix(pstr)
        H += coeff_c * P
    return H


def basis_index_from_bitstring(bitstr: str) -> int:
    # bitstr is like '1100' with leftmost = qubit n-1
    return int(bitstr, 2)


def trotterize_unitary_from_terms(qh_dict, t: float, hbar: float = 1.0, steps: int = 1):
    # First-order Trotter: U ≈ (∏_j exp(-i c_j P_j t/steps / hbar))^steps
    # The product follows the order of the strings in the JSON.
    terms = []
    for pstr, coeff in qh_dict.items():
        P = pauli_string_to_matrix(pstr)
        terms.append((pstr, complex(coeff), P))

    # build single step
    dt = t / float(steps)
    U_step = np.eye(2 ** len(next(iter(qh_dict.keys()))), dtype=np.complex128)
    for (pstr, c, P) in terms:
        U_term = expm(-1j * c * P * (dt / hbar))
        if not np.all(np.isfinite(U_term)):
            raise RuntimeError(f"expm non-finite for term {pstr} coeff={c}")
        U_step = U_term @ U_step
        if not np.all(np.isfinite(U_step)):
            raise RuntimeError(f"U_step non-finite after term {pstr} coeff={c}")

    # full U via repeated matrix multiplication (no re-orthogonalisation: the
    # unitarity check below must be able to see numerical drift)
    U = np.eye(U_step.shape[0], dtype=np.complex128)
    for _ in range(steps):
        U = U_step @ U

    # diagnostica finale
    unitary_err = np.linalg.norm(U @ U.conj().T - np.eye(U.shape[0]))
    print(f'Trotter U | unitary check ||U U† - I||_F = {unitary_err:.2e}')
    return U


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Run QPE from a molecule JSON (qubit_hamiltonian).')
    parser.add_argument('molecule', nargs='?', default=None, help='Path to molecule JSON (qubit_hamiltonian).')
    parser.add_argument('--n', type=int, default=5, help='Number of phase (ancilla) qubits.')
    parser.add_argument('--shots', type=int, default=1024, help='Number of shots.')
    parser.add_argument('--t', type=float, default=0.6, help='Evolution time tau (overrides JSON).')
    parser.add_argument('--hbar', type=float, default=1, help='Reduced Planck constant (overrides JSON).')
    parser.add_argument('--trotter-steps', type=int, default=3, help='Number of trotter steps r for first-order Trotterization.')
    parser.add_argument('--hf-bits', type=str, default=None,
                        help="Use this computational basis bitstring as psi (e.g. '0101'). "
                             "If no state option is given, the Hartree-Fock state is computed from n_orbs and n_elec.")
    parser.add_argument('--evec-index', type=int, default=None, help='Use the k-th exact eigenvector of H as psi.')
    parser.add_argument('--psi-coefs', type=str, default=None,
                        help='Complex coefficients for --psi-eig or --psi-bits (e.g. "1,0.5").')
    parser.add_argument('--psi-eig', type=str, default=None, help='Eigenvector indices combined with --psi-coefs (e.g. "0,3").')
    parser.add_argument('--psi-bits', type=str, default=None,
                        help='Superposition of basis states (e.g. "0101,1001"); equal coefficients if --psi-coefs is missing.')
    parser.add_argument('--peak-window', type=int, default=2, help='Points per side around the peak for the neighbour mean and the fit.')
    parser.add_argument('--eigenstate-to-overlap', type=int, default=0, help="Index of the eigenstate (ordered by energy) you aim to overlap with (default=0 for ground state). Then the algorithm will report the best HF bitstring overlap with that eigenstate.")
    parser.add_argument('--vqe-asats', default=False, help='if set, take the psi state from the VQE ASATS output instead of the Hartree-Fock state. This is useful for testing how well QPE can refine a VQE state that is close to the target eigenstate.') #TBD
    parser.add_argument('--use-trotter', action='store_true', help='If set, use the Trotterized unitary instead of the exact matrix exponential for the QPE simulation.')
    parser.add_argument('--seed', type=int, default=None, help='Seed for transpilation and simulation.')
    parser.add_argument('--power-mode', choices=POWER_MODES, default='matrix',
                        help='"matrix": one controlled U^(2^k) per control qubit; "repeat": 2^k controlled U gates.')
    return parser.parse_args(argv)


def select_state(args, n_qubits, eigvecs, hf_auto):
    """Return (psi, description). Exactly one state source may be given."""
    sources = [name for name, given in (("--hf-bits", args.hf_bits is not None),
                                        ("--evec-index", args.evec_index is not None),
                                        ("--psi-eig", args.psi_eig is not None),
                                        ("--psi-bits", args.psi_bits is not None)) if given]
    if len(sources) > 1:
        raise SystemExit(f"error: choose only one initial state option, got {', '.join(sources)}.")
    if args.psi_coefs is not None and not sources[:1] in (["--psi-eig"], ["--psi-bits"]):
        raise SystemExit("error: --psi-coefs needs --psi-eig or --psi-bits.")
    dim = 2 ** n_qubits
    if args.psi_bits is not None:
        bits = pu.parse_csv_bits(args.psi_bits, n_qubits)
        coefs = pu.parse_csv_complex(args.psi_coefs) if args.psi_coefs is not None else None
        psi = pu.psi_from_bitstrings(bits, coefs)
        return psi, "basis superposition " + pu.describe_combination(coefs or [1.0] * len(bits), bits)
    if args.psi_eig is not None:
        if args.psi_coefs is None:
            raise SystemExit("error: --psi-eig needs --psi-coefs.")
        coefs = pu.parse_csv_complex(args.psi_coefs)
        idxs = pu.parse_csv_ints(args.psi_eig)
        psi = pu.psi_from_eigenvectors(coefs, idxs, eigvecs)
        return psi, "eigenvector superposition " + pu.describe_combination(coefs, [f"v{j}" for j in idxs])
    if args.evec_index is not None:
        k = args.evec_index
        if not 0 <= k < dim:
            raise SystemExit(f"error: --evec-index must be between 0 and {dim - 1}.")
        return eigvecs[:, k].astype(np.complex128), f"exact eigenvector v{k}"
    bits = args.hf_bits if args.hf_bits is not None else hf_auto
    if bits is None:
        raise SystemExit("error: Hartree-Fock state not available (see warning above); pass --hf-bits.")
    pu.parse_csv_bits(bits, n_qubits)
    psi = np.zeros(dim, dtype=np.complex128)
    psi[basis_index_from_bitstring(bits)] = 1.0
    label = "Hartree-Fock (computed)" if args.hf_bits is None else "basis state (--hf-bits)"
    return psi, f"{label} |{bits}>"


def main(argv=None):
    _ensure_repo_root_cwd()
    args = parse_args(argv)

    base_dir = Path(__file__).resolve().parent
    mol_path = Path(args.molecule) if args.molecule else base_dir.parent.parent / 'molecules' / 'H2_sto-3g_qubit_hamiltonian.json'
    mol_path = mol_path.resolve()
    if not mol_path.exists():
        raise FileNotFoundError(f'Molecule JSON not found: {mol_path}')

    # results directory per-molecule
    results_root = base_dir.parent / 'qpe_results' / mol_path.stem
    results_root.mkdir(parents=True, exist_ok=True)
    # one unique base name for log, JSON and PNG of this run (safe with parallel runs)
    stem, main_log = pu.reserve_run_stem(results_root)
    json_path = results_root / f'{stem}_run.json'
    t_start = time.time()

    with pu.tee_output(main_log, 'w'):
        print(f'Loading molecule JSON from: {mol_path}')
        data = load_json(str(mol_path))
        qh = data.get('qubit_hamiltonian')
        if qh is None:
            raise ValueError('molecule JSON must contain key "qubit_hamiltonian"')

        n_qubits = len(next(iter(qh.keys())))
        dim = 2 ** n_qubits
        n = args.n
        N = 2 ** n
        tau = float(args.t)
        hbar = float(args.hbar)
        nuc_energy = data.get('nuc_energy')
        nuc_energy = None if nuc_energy is None else float(nuc_energy)

        # build H (dense) from qubit_hamiltonian
        H = build_h_from_qubit_hamiltonian(qh)
        anti_norm = np.linalg.norm(H - H.conj().T)
        print(f'Constructed H from qubit_hamiltonian (t = {n_qubits} qubits, dim = {dim}).')
        print(f'Anti-Hermitian norm ||H - H^†||_F = {anti_norm:.3e}')
        if anti_norm > 1e-12:
            raise ValueError(f'Hamiltonian is not Hermitian: ||H - H^†||_F = {anti_norm:.3e}.\n'
                             'Please check the input qubit_hamiltonian or symmetrize the matrix before running.')
        if not np.all(np.isfinite(H)):
            raise ValueError('Hamiltonian contains non-finite entries (NaN or Inf)')

        print(f'Phase qubits (m): {n}   N = 2^m = {N}   tau = {tau}   hbar = {hbar}')
        print(f'shots = {args.shots}   seed = {args.seed}   power mode = {args.power_mode}')

        eigvals, eigvecs = np.linalg.eigh(H)
        print("\n=== Exact eigenvalues of H ===")
        for i, e in enumerate(eigvals):
            print(f"  E_{i} = {e:.6f} Ha  |  phi = {pu.fmt_phase(pu.energy_to_phase(e, tau, hbar))}  |  "
                  f"l expected = {pu.expected_l(e, tau, N, hbar):.2f}")

        # h_I and Lambda straight from the Pauli coefficients
        h_I = pu.identity_coefficient(qh)
        L = pu.pauli_lambda(qh)
        alias = pu.aliasing_check(eigvals, tau, h_I, L, hbar)
        print()
        pu.print_aliasing(alias, tau)

        if nuc_energy is None:
            print("NOTE: nuc_energy missing in the JSON: only electronic energies are reported.")
        else:
            print(f"nuc_energy = {nuc_energy:.6f}  ->  exact total ground energy = {eigvals[0] + nuc_energy:.6f}")

        # unitary: exact, or Trotterized with r = --trotter-steps
        U_exact = expm(-1j * H * (tau / hbar))
        steps = max(1, int(args.trotter_steps))
        trotter_info = {"used": bool(args.use_trotter), "steps": steps if args.use_trotter else None}
        if args.use_trotter:
            print(f'\nTrotterizing with r = {steps} steps, tau = {tau}, hbar = {hbar} (strings in JSON order).')
            U_run = trotterize_unitary_from_terms(qh, t=tau, hbar=hbar, steps=steps)
        else:
            U_run = U_exact

        # Hartree-Fock state from n_orbs / n_elec (block ordering)
        hf_auto, hf_warn = pu.hf_bitstring(n_qubits, data.get('n_orbs'), data.get('n_elec'))
        print()
        if hf_warn:
            print(f"WARNING: {hf_warn}")
        else:
            print(f"Hartree-Fock bitstring (qubit 0 = rightmost) from n_orbs={data.get('n_orbs')}, "
                  f"n_elec={data.get('n_elec')}: {hf_auto}")

        psi, description = select_state(args, n_qubits, eigvecs, hf_auto)
        levels = pu.eigen_levels(eigvals, eigvecs, psi)
        print(f"\nInitial state: {description}")
        pu.print_levels(levels)

        print("\n=== Analytic phase check (components of psi) ===")
        for lv in levels:
            if lv['weight'] > pu.WEIGHT_TOL:
                e = lv['energy']
                print(f"  E = {e:.6f} Ha | weight = {lv['weight']:.4f} | "
                      f"phi = {pu.fmt_phase(pu.energy_to_phase(e, tau, hbar))} | l = {pu.expected_l(e, tau, N, hbar):.2f}")
        print(f"  ||psi|| = {np.linalg.norm(psi):.6f}")
        print(f"  ||U U† - I|| (exact U) = {np.linalg.norm(U_exact @ U_exact.conj().T - np.eye(dim)):.2e}")

        # best basis state for a target eigenstate (diagnostic only)
        target_idx = int(args.eigenstate_to_overlap)
        if not 0 <= target_idx < len(eigvals):
            raise ValueError(f'--eigenstate-to-overlap must be between 0 and {len(eigvals) - 1}')
        n_elec = data.get('n_elec')
        total_elec = int(sum(n_elec)) if isinstance(n_elec, (list, tuple)) else None
        v_target = eigvecs[:, target_idx]
        cand = [i for i in range(dim) if total_elec is None or bin(i).count('1') == total_elec]
        probs = np.abs(v_target[cand]) ** 2
        best_i = cand[int(np.argmax(probs))]
        psi_overlap = float(np.abs(np.vdot(v_target, psi)) ** 2)
        print(f"\n=== Best basis state for eigenstate {target_idx} (E = {eigvals[target_idx]:.6f}) ===")
        print(f"Best bitstring: {format(best_i, f'0{n_qubits}b')} with overlap {float(np.max(probs)):.6f}")
        print(f"Overlap of the chosen psi with eigenstate {target_idx}: {psi_overlap:.6f}")

        # QPE
        print('\n=== Single run (molecule) ===')
        print(f'Output directory: {results_root}')
        t0 = time.time()
        counts, circuit = run_qpe(psi, U_run, n=n, shots=args.shots, power_mode=args.power_mode, seed=args.seed)
        elapsed = time.time() - t0
        counts_arr = pu.counts_to_array(counts, n)

        # theoretical distribution from the unitary actually run
        if args.use_trotter:
            th_phases, Z = pu.unitary_spectrum(U_run)
            th_weights = np.abs(Z.conj().T @ psi) ** 2
        else:
            th_phases = pu.energy_to_phase(eigvals, tau, hbar)
            th_weights = np.abs(eigvecs.conj().T @ psi) ** 2
        theory, ref, est = pu.analyse_run(counts_arr, tau, hbar, h_I, th_phases, th_weights, levels,
                                          window=args.peak_window, nuc_energy=nuc_energy)
        pu.print_estimates(est, ref=ref, nuc_energy=nuc_energy, theory=theory)
        print(f"QPE time: {elapsed:.3f} s   applications of U(tau): {2 ** n - 1}")

        if args.use_trotter:
            diag = pu.trotter_diagnostics(U_run, U_exact, eigvecs[:, ref['indices']], tau, h_I, hbar)
            trotter_info.update(diag)
            print(f"\nTrotter r = {steps}: ||U U† - I||_2 = {diag['unitarity_error_spectral']:.2e}   "
                  f"||U_T - U_exact||_2 = {diag['distance_to_exact_spectral']:.4e}")
            print(f"Effective energy of the reference level under U_T: {diag['effective_energy']:.6f} "
                  f"(exact {ref['energy']:.6f}, shift {diag['effective_energy'] - ref['energy']:+.6f}, "
                  f"overlap {diag['effective_overlap']:.4f})")

        if circuit.size() <= 40:
            print(circuit.draw(fold=80, output='text'))
        else:
            print(f"Circuit: {circuit.num_qubits} qubits, ops {dict(circuit.count_ops())} (too large to draw)")

        output_file = results_root / f'{stem}_molecule_single_run.png'
        e_peak = est['peak']['energy']
        plot(counts_arr, best_k=est['peak_l'], n=n, shots=args.shots, output_dir=str(output_file),
             energy=e_peak, total_energy=None if nuc_energy is None else e_peak + nuc_energy)

        record = pu.base_record(system=data.get('name', mol_path.stem), m=n, t_qubits=n_qubits, tau=tau, hbar=hbar,
                                shots=args.shots, seed=args.seed, power_mode=args.power_mode,
                                trotter=trotter_info, aliasing=alias, nuc_energy=nuc_energy)
        record["input_file"] = str(mol_path)
        if hf_warn:
            record["warnings"].append(hf_warn)
        record["hartree_fock_bits"] = hf_auto
        entry = pu.run_entry(counts_arr, theory, est, ref, nuc_energy, n, elapsed)
        entry["initial_state"] = pu.state_record(description, psi, levels)
        entry["plot"] = str(output_file)
        record["run"] = entry
        record["total_time_s"] = time.time() - t_start
        pu.save_record(json_path, record)
        print(f'\nLog: {main_log}')
        print(f'JSON: {json_path}')


if __name__ == '__main__':
    main()
