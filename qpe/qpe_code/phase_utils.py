"""Shared QPE post-processing utilities.

Notation (same as the thesis):
    m     = number of control (phase) qubits        -> "n" in the scripts
    t     = number of target (state) qubits         -> "m" in the scripts
    tau   = evolution time, U = exp(-i H tau / hbar) -> "t" in the scripts
    l     = measured integer, N = 2^m, phi = l / N
    h_I   = coefficient of the identity Pauli string
    L     = Lambda = sum of |h_j| over all non-identity Pauli strings
    W     = 2*pi*hbar / tau, width of the energy window seen by QPE

Every formula used by run_from_hamiltonian.py, run_from_molecule.py and
main.py lives here, so the three scripts cannot drift apart.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

import numpy as np
from scipy.linalg import schur
from scipy.optimize import minimize_scalar

REPO_ROOT = Path(__file__).resolve().parents[2]

# eigenvalues closer than this are treated as one degenerate level
DEGENERACY_TOL = 1e-6
# weights below this are not reported
WEIGHT_TOL = 1e-6


# --------------------------------------------------------------------------
# Output: everything goes both to the terminal and to the log file
# --------------------------------------------------------------------------

class _Tee:
    def __init__(self, *streams):
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", None) or "utf-8"

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


def run_timestamp():
    return time.strftime("%Y-%m-%d_%H.%M.%S")


def _stem_candidates(timestamp):
    yield timestamp
    i = 2
    while True:
        yield f"{timestamp}_{i}"
        i += 1


def reserve_run_stem(results_root, timestamp=None, log_suffix="_run.log"):
    """Reserve a unique base name for the log, JSON and PNG files of one run.

    The log file is created with O_CREAT | O_EXCL, which is atomic: two runs
    started in the same second (even in parallel processes) can never get the
    same name. The second one gets <timestamp>_2, then _3, ... A stem is also
    skipped when other files already use it (e.g. a PNG of an older run).
    Returns (stem, log_path); the log file exists and is empty.
    """
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    timestamp = timestamp or run_timestamp()
    for stem in _stem_candidates(timestamp):
        log_path = results_root / f"{stem}{log_suffix}"
        try:
            fd = os.open(log_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.close(fd)
        # files "<stem>_<something>" of other runs; "<stem>_<k>_..." belongs to another stem
        other_stem = re.compile(re.escape(stem) + r"_\d+_")
        taken = [p for p in results_root.glob(f"{glob_escape(stem)}_*")
                 if p != log_path and not other_stem.match(p.name)]
        if taken:
            os.remove(log_path)
            continue
        return stem, log_path


def reserve_run_dir(parent, timestamp=None):
    """Create a unique directory parent/<timestamp>[_2, _3, ...] atomically (mkdir)."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    timestamp = timestamp or run_timestamp()
    for stem in _stem_candidates(timestamp):
        path = parent / stem
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path


def glob_escape(text):
    return re.sub(r"([\[\]*?])", r"[\1]", text)


@contextmanager
def tee_output(log_path, mode="a"):
    """Print to the current stdout and append to log_path at the same time."""
    with open(log_path, mode, encoding="utf-8") as f:
        with redirect_stdout(_Tee(sys.stdout, f)):
            yield


# --------------------------------------------------------------------------
# A1: energy <-> phase
# --------------------------------------------------------------------------

def clean_phase(phi, decimals=12):
    """Reduce phi to [0, 1); a value that rounds to 1 becomes 0."""
    p = np.mod(np.asarray(phi, dtype=float), 1.0)
    p = np.where(np.round(p, decimals) >= 1.0, 0.0, p)
    return float(p) if p.ndim == 0 else p


def fmt_phase(phi, decimals=4):
    return f"{clean_phase(phi, decimals):.{decimals}f}"


def energy_to_phase(E, tau, hbar=1.0):
    """phi = (-E * tau / (2*pi*hbar)) mod 1."""
    return clean_phase(-np.asarray(E, dtype=float) * tau / (2.0 * np.pi * hbar))


def energy_window(tau, h_I, hbar=1.0):
    """Energy window [h_I - W/2, h_I + W/2) in which QPE reads energies unambiguously."""
    W = 2.0 * np.pi * hbar / tau
    return h_I - W / 2.0, h_I + W / 2.0, W


def phase_to_energy(phi, tau, h_I, hbar=1.0):
    """E = h_I + ((-W*phi - h_I + W/2) mod W) - W/2, with W = 2*pi*hbar/tau.

    Picks the energy compatible with phi inside the window of width W centred
    on h_I. Works for positive and negative energies alike.
    """
    W = 2.0 * np.pi * hbar / tau
    phi = np.asarray(phi, dtype=float)
    E = h_I + np.mod(-W * phi - h_I + W / 2.0, W) - W / 2.0
    return float(E) if E.ndim == 0 else E


def expected_l(E, tau, N, hbar=1.0):
    """Expected (non-integer) measurement l = N * phi, with N*phi -> 0 when it rounds to N."""
    val = energy_to_phase(E, tau, hbar) * N
    val = np.where(np.round(val, 2) >= N, 0.0, val)
    return float(val) if np.ndim(val) == 0 else val


# --------------------------------------------------------------------------
# A4: Pauli norm Lambda, safe tau and aliasing
# --------------------------------------------------------------------------

def pauli_terms_from_matrix(H):
    """Decompose a Hermitian 2^t x 2^t matrix into Pauli strings {label: coefficient}."""
    from qiskit.quantum_info import SparsePauliOp

    op = SparsePauliOp.from_operator(np.asarray(H, dtype=np.complex128))
    return {label: complex(c) for label, c in zip(op.paulis.to_labels(), op.coeffs)}


def identity_coefficient(terms):
    """h_I: coefficient of the all-identity string (0 if absent)."""
    for label, c in terms.items():
        if set(label) == {"I"}:
            return float(np.real(complex(c)))
    return 0.0


def pauli_lambda(terms):
    """L = sum of |h_j| over all non-identity Pauli strings."""
    return float(sum(abs(complex(c)) for label, c in terms.items() if set(label) != {"I"}))


def tau_safe_limit(L, hbar=1.0):
    """tau < pi*hbar/L guarantees no aliasing: spec(H) lies in [h_I - L, h_I + L]."""
    return float("inf") if L == 0 else float(np.pi * hbar / L)


def auto_tau(L, scale_factor=0.95, hbar=1.0):
    return float(scale_factor * tau_safe_limit(L, hbar))


def aliasing_check(eigvals, tau, h_I, L, hbar=1.0):
    """Return limit, window and the warnings about aliasing (possible / actual)."""
    limit = tau_safe_limit(L, hbar)
    lo, hi, W = energy_window(tau, h_I, hbar)
    warnings = []
    guaranteed = tau < limit
    if not guaranteed:
        warnings.append(
            f"tau = {tau:g} exceeds the safe limit pi*hbar/L = {limit:.6g}: "
            "absence of aliasing is NOT guaranteed."
        )
    outside = []
    if eigvals is not None:
        ev = np.sort(np.real(np.asarray(eigvals)))
        outside = [float(e) for e in ev if not (lo <= e < hi)]
        if outside:
            uniq = sorted(set(np.round(outside, 6)))
            warnings.append(
                f"ALIASING: {len(outside)} exact eigenvalue(s) fall outside the window "
                f"[{lo:.6f}, {hi:.6f}): {', '.join(f'{e:.6f}' for e in uniq)}. "
                "Their measured phases map to wrong energies."
            )
    return {
        "h_I": float(h_I),
        "Lambda": float(L),
        "tau_limit": limit,
        "aliasing_guaranteed_absent": bool(guaranteed),
        "window": [float(lo), float(hi)],
        "window_width": float(W),
        "eigenvalues_outside_window": outside,
        "warnings": warnings,
    }


def print_aliasing(info, tau):
    print(f"h_I = {info['h_I']:.6f}   L (Lambda) = {info['Lambda']:.6f}")
    print(f"Safe limit tau < pi*hbar/L = {info['tau_limit']:.6f}   (tau used = {tau:g})")
    lo, hi = info["window"]
    print(f"Energy window [h_I - W/2, h_I + W/2) = [{lo:.6f}, {hi:.6f})   W = {info['window_width']:.6f}")
    for w in info["warnings"]:
        print(f"WARNING: {w}")


# --------------------------------------------------------------------------
# Eigen-decomposition of psi and theoretical distribution
# --------------------------------------------------------------------------

def eigen_levels(eigvals, eigvecs, psi, tol=DEGENERACY_TOL):
    """Group eigenvalues into (possibly degenerate) levels and give |<level|psi>|^2.

    Returns a list of dicts sorted by energy: energy, weight, indices.
    """
    eigvals = np.real(np.asarray(eigvals))
    order = np.argsort(eigvals)
    amps = np.abs(eigvecs.conj().T @ psi) ** 2
    levels = []
    for i in order:
        if levels and abs(eigvals[i] - levels[-1]["energy"]) < tol:
            levels[-1]["indices"].append(int(i))
            levels[-1]["weight"] += float(amps[i])
        else:
            levels.append({"energy": float(eigvals[i]), "weight": float(amps[i]), "indices": [int(i)]})
    return levels


def reference_level(levels):
    """Level with the largest weight in psi: the energy the estimates are compared to."""
    return max(levels, key=lambda lv: lv["weight"])


def print_levels(levels):
    print("Weights of psi on the eigenstates |<E_j|psi>|^2 (degenerate levels summed):")
    for lv in levels:
        if lv["weight"] > WEIGHT_TOL:
            idx = ",".join(str(i) for i in lv["indices"])
            print(f"  E = {lv['energy']:+.6f}  weight = {lv['weight']:.4f}  (eigenstate index {idx})")


def qpe_probability(phi, l, N):
    """P(l) = sin^2(pi*N*d) / (N^2 sin^2(pi*d)), d = phi - l/N; P = 1 when d is an integer."""
    d = np.asarray(phi, dtype=float) - np.asarray(l, dtype=float) / N
    s = np.sin(np.pi * d)
    num = np.sin(np.pi * N * d)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = num ** 2 / (N ** 2 * s ** 2)
    return np.where(np.abs(s) < 1e-12, 1.0, p)


def theoretical_distribution(phases, weights, N):
    """P(l) = sum_j |c_j|^2 P_j(l) over the eigenphases of the unitary actually run."""
    ls = np.arange(N)
    dist = np.zeros(N)
    for phi, w in zip(phases, weights):
        if w > 0:
            dist += w * qpe_probability(phi, ls, N)
    return dist


def unitary_spectrum(U):
    """Eigenphases and orthonormal eigenvectors of a (normal) unitary via complex Schur."""
    T, Z = schur(np.asarray(U, dtype=np.complex128), output="complex")
    phases = clean_phase(np.angle(np.diag(T)) / (2.0 * np.pi))
    return np.atleast_1d(phases), Z


# --------------------------------------------------------------------------
# A2: the four estimates
# --------------------------------------------------------------------------

def counts_to_array(counts, m):
    arr = np.zeros(2 ** int(m), dtype=int)
    for bitstring, c in counts.items():
        arr[int(bitstring, 2)] = int(c)
    return arr


def _window(counts, peak, window):
    N = len(counts)
    offsets = np.arange(-window, window + 1)
    ls = peak + offsets  # unwrapped integers: correct also near l = 0 and l = N-1
    return ls, counts[np.mod(ls, N)]


def neighbour_phase(counts, peak, window=2):
    """Weighted mean of (peak + k)/N for k = -window..window (unwrapped)."""
    N = len(counts)
    ls, c = _window(counts, peak, window)
    if c.sum() == 0:
        return float("nan")
    return float(np.dot(ls, c) / c.sum() / N)


def fit_phase(counts, peak, window=2, grid_points=2001):
    """phi maximising sum_l counts(l) log(P(l)/sum_window P) on the same window.

    Search within half a step of the peak: fine grid, then bounded refinement.
    """
    N = len(counts)
    ls, c = _window(counts, peak, window)
    c = c.astype(float)

    def nll(phi):
        p = np.clip(qpe_probability(phi, ls, N), 1e-300, None)
        return -float(np.sum(c * np.log(p / p.sum())))

    lo, hi = (peak - 0.5) / N, (peak + 0.5) / N
    grid = np.linspace(lo, hi, grid_points)
    vals = np.array([nll(x) for x in grid])
    x0 = grid[int(np.argmin(vals))]
    step = (hi - lo) / (grid_points - 1)
    res = minimize_scalar(nll, bounds=(max(lo, x0 - step), min(hi, x0 + step)),
                          method="bounded", options={"xatol": 1e-14})
    best = res.x if res.fun <= nll(x0) else x0
    return float(best)


def compute_estimates(counts, tau, h_I, hbar=1.0, window=2, E_ref=None, nuc_energy=None):
    """Peak, global mean, neighbour mean and fit, each in phase and energy.

    The main result is always the peak. E_ref is used only to report signed
    errors, never to choose between the estimates.
    """
    counts = np.asarray(counts)
    N = len(counts)
    shots = int(counts.sum())
    if shots == 0:
        raise RuntimeError("No counts returned from QPE (total counts = 0)")
    peak = int(np.argmax(counts))

    energies_all = phase_to_energy(np.arange(N) / N, tau, h_I, hbar)
    phases = {
        "peak": peak / N,
        "neighbour_mean": neighbour_phase(counts, peak, window),
        "fit": fit_phase(counts, peak, window),
    }
    energies = {
        "peak": phase_to_energy(phases["peak"], tau, h_I, hbar),
        "global_mean": float(np.dot(energies_all, counts) / shots),
        "neighbour_mean": phase_to_energy(phases["neighbour_mean"], tau, h_I, hbar),
        "fit": phase_to_energy(phases["fit"], tau, h_I, hbar),
    }
    # phase equivalent of the global energy mean (for reference only)
    phases["global_mean"] = energy_to_phase(energies["global_mean"], tau, hbar)

    out = {"peak_l": peak, "peak_count": int(counts[peak]), "shots": shots, "N": N, "window": int(window)}
    for name in ("peak", "global_mean", "neighbour_mean", "fit"):
        est = {"phase": clean_phase(phases[name]), "energy": float(energies[name])}
        if E_ref is not None:
            est["error"] = float(energies[name] - E_ref)
        if nuc_energy is not None:
            est["total_energy"] = float(energies[name] + nuc_energy)
        out[name] = est
    return out


def analyse_run(counts_arr, tau, hbar, h_I, theory_phases, theory_weights, levels,
                window=2, nuc_energy=None):
    """Theory P(l), reference level and the four estimates for one QPE run."""
    N = len(counts_arr)
    theory = theoretical_distribution(theory_phases, theory_weights, N)
    ref = reference_level(levels)
    est = compute_estimates(counts_arr, tau, h_I, hbar, window=window, E_ref=ref["energy"],
                            nuc_energy=nuc_energy)
    est["peak"]["probability_measured"] = est["peak_count"] / est["shots"]
    est["peak"]["probability_theory"] = float(theory[est["peak_l"]])
    return theory, ref, est


def print_estimates(est, ref=None, nuc_energy=None, theory=None):
    N = est["N"]
    l = est["peak_l"]
    line = f"Peak: l = {l}/{N}, phi = {fmt_phase(l / N, 6)}, count {est['peak_count']}/{est['shots']}"
    if theory is not None:
        line += f" (P theory = {theory[l]:.4f})"
    print(line)
    if ref is not None:
        idx = ",".join(str(i) for i in ref["indices"])
        print(f"Reference: eigenstate {idx}, E_exact = {ref['energy']:.6f}, weight in psi = {ref['weight']:.4f}")
    print(f"  {'estimate':<15}{'phase':>10}{'energy':>14}{'error':>14}")
    for name in ("peak", "global_mean", "neighbour_mean", "fit"):
        e = est[name]
        err = f"{e['error']:+.6f}" if "error" in e else "-"
        print(f"  {name:<15}{fmt_phase(e['phase'], 6):>10}{e['energy']:>14.6f}{err:>14}")
    print(f"Main result (peak): E = {est['peak']['energy']:.6f}")
    if nuc_energy is not None:
        print(f"  electronic energy E          = {est['peak']['energy']:.6f}")
        print(f"  total energy E + nuc_energy  = {est['peak']['energy'] + nuc_energy:.6f}  (nuc_energy = {nuc_energy:.6f})")


# --------------------------------------------------------------------------
# A3: Hartree-Fock bitstring (block ordering: alpha 0..n_orbs-1, beta n_orbs..)
# --------------------------------------------------------------------------

def hf_bitstring(n_qubits, n_orbs, n_elec):
    """Return (bitstring, warning). Qubit 0 is the rightmost character.

    Spin orbitals are in blocks: qubits 0..n_orbs-1 are spin up, n_orbs..2*n_orbs-1
    spin down. With n_elec = [na, nb], qubits 0..na-1 and n_orbs..n_orbs+nb-1 are on.
    """
    if n_orbs is None or n_elec is None:
        return None, "n_orbs or n_elec missing in the JSON: cannot build the Hartree-Fock state."
    if not isinstance(n_elec, (list, tuple)) or len(n_elec) != 2:
        return None, (f"n_elec = {n_elec!r} is not a pair [n_alpha, n_beta]: "
                      "cannot place electrons per spin, Hartree-Fock state not built.")
    na, nb = int(n_elec[0]), int(n_elec[1])
    n_orbs = int(n_orbs)
    if n_qubits != 2 * n_orbs:
        return None, f"n_qubits = {n_qubits} != 2*n_orbs = {2 * n_orbs}: block ordering does not apply."
    if na > n_orbs or nb > n_orbs:
        return None, f"n_elec = {n_elec} does not fit in n_orbs = {n_orbs}."
    bits = ["0"] * n_qubits
    for q in list(range(na)) + list(range(n_orbs, n_orbs + nb)):
        bits[n_qubits - 1 - q] = "1"
    return "".join(bits), None


# --------------------------------------------------------------------------
# A6: initial states
# --------------------------------------------------------------------------

def parse_csv_complex(text):
    return [complex(p.strip().replace("J", "j")) for p in str(text).split(",") if p.strip()]


def parse_csv_ints(text):
    return [int(p.strip()) for p in str(text).split(",") if p.strip()]


def parse_csv_bits(text, n_qubits):
    bits = [p.strip() for p in str(text).split(",") if p.strip()]
    for b in bits:
        if len(b) != n_qubits or set(b) - {"0", "1"}:
            raise ValueError(f"'{b}' is not a {n_qubits}-bit binary string.")
    return bits


def normalize(psi):
    psi = np.asarray(psi, dtype=np.complex128)
    norm = np.linalg.norm(psi)
    if norm == 0:
        raise ValueError("The requested initial state has zero norm.")
    return psi / norm


def psi_from_eigenvectors(coefs, indices, eigvecs):
    if len(coefs) != len(indices):
        raise ValueError(f"--psi-coefs has {len(coefs)} values but --psi-eig has {len(indices)}.")
    dim = eigvecs.shape[0]
    psi = np.zeros(dim, dtype=np.complex128)
    for c, j in zip(coefs, indices):
        if not 0 <= j < eigvecs.shape[1]:
            raise ValueError(f"Eigenvector index {j} out of range 0..{eigvecs.shape[1] - 1}.")
        psi += c * eigvecs[:, j]
    return normalize(psi)


def psi_from_bitstrings(bitstrings, coefs=None):
    n = len(bitstrings[0])
    if coefs is None:
        coefs = [1.0] * len(bitstrings)
    if len(coefs) != len(bitstrings):
        raise ValueError(f"--psi-coefs has {len(coefs)} values but --psi-bits has {len(bitstrings)}.")
    psi = np.zeros(2 ** n, dtype=np.complex128)
    for c, b in zip(coefs, bitstrings):
        psi[int(b, 2)] += c
    return normalize(psi)


def describe_combination(coefs, labels):
    return " + ".join(f"({complex(c):g})|{lab}>" for c, lab in zip(coefs, labels))


# --------------------------------------------------------------------------
# B10: Trotter diagnostics
# --------------------------------------------------------------------------

def trotter_diagnostics(U_trotter, U_exact, ref_vectors, tau, h_I, hbar=1.0):
    """Unitarity, spectral distance and effective energy of the reference level.

    The effective energy is the phase of the U_trotter eigenvector with the
    largest overlap with the exact reference eigenspace, converted with A1.
    """
    dim = U_trotter.shape[0]
    unitarity = float(np.linalg.norm(U_trotter @ U_trotter.conj().T - np.eye(dim), ord=2))
    distance = float(np.linalg.norm(U_trotter - U_exact, ord=2))
    phases, Z = unitary_spectrum(U_trotter)
    proj = np.linalg.norm(np.asarray(ref_vectors).conj().T @ Z, axis=0) ** 2
    i = int(np.argmax(proj))
    return {
        "unitarity_error_spectral": unitarity,
        "distance_to_exact_spectral": distance,
        "effective_phase": float(phases[i]),
        "effective_energy": phase_to_energy(phases[i], tau, h_I, hbar),
        "effective_overlap": float(proj[i]),
    }


# --------------------------------------------------------------------------
# B9: run records
# --------------------------------------------------------------------------

def eigenstate_seed(seed, k):
    """Seed of the k-th eigenstate run with --run-all-eigenstates: S + k, or None without --seed."""
    return None if seed is None else int(seed) + int(k)


def git_commit():
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip() != ""
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (complex, np.complexfloating)):
        return {"re": float(np.real(obj)), "im": float(np.imag(obj))}
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)
    return obj


def state_record(description, psi, levels):
    rec = {"description": description,
           "weights": [{"energy": lv["energy"], "weight": lv["weight"], "indices": lv["indices"]}
                       for lv in levels if lv["weight"] > WEIGHT_TOL]}
    if len(psi) <= 256:
        rec["amplitudes"] = [complex(a) for a in psi]
    return rec


def run_entry(counts, theory, est, ref, nuc_energy, m, elapsed):
    entry = {
        "counts": np.asarray(counts),
        "theory_P": np.asarray(theory),
        "estimates": est,
        "reference": {"energy_exact": ref["energy"], "weight": ref["weight"], "indices": ref["indices"]},
        "u_applications": 2 ** int(m) - 1,  # applications of U(tau) in the algorithm, in every power mode
        "qpe_time_s": float(elapsed),
    }
    if nuc_energy is not None:
        entry["reference"]["total_energy_exact"] = ref["energy"] + nuc_energy
    return entry


def base_record(system, m, t_qubits, tau, hbar, shots, seed, power_mode, trotter, aliasing, nuc_energy):
    return {
        "system": system,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "commit": git_commit(),
        "m_control_qubits": int(m),
        "t_target_qubits": int(t_qubits),
        "tau": float(tau),
        "hbar": float(hbar),
        "shots": int(shots),
        "seed": seed,
        "power_mode": power_mode,
        "trotter": trotter,
        "h_I": aliasing["h_I"],
        "Lambda": aliasing["Lambda"],
        "tau_limit": aliasing["tau_limit"],
        "window": aliasing["window"],
        "eigenvalues_outside_window": aliasing["eigenvalues_outside_window"],
        "warnings": list(aliasing["warnings"]),
        "nuc_energy": nuc_energy,
    }


def save_record(path, record):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(record), f, indent=1)
    return path
