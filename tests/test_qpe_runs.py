"""Sampled QPE runs (10000 shots, fixed seed) against the reference values."""

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from conftest import SEED, SHOTS, basis_state, exact_unitary, theory_for
from qpe.qpe_code import phase_utils as pu
from qpe.qpe_code.qpe_runner import build_qpe_circuit, run_qpe
from qpe.qpe_code.run_from_molecule import trotterize_unitary_from_terms
from test_phase_utils import TABLE_8x8


def sample(psi, U, m, seed=SEED, power_mode="matrix"):
    counts, _ = run_qpe(psi, U, n=m, shots=SHOTS, power_mode=power_mode, seed=seed)
    return pu.counts_to_array(counts, m)


def within_noise(measured, p, k=4.0):
    """|measured - p| within k standard deviations of a binomial with SHOTS trials."""
    sigma = np.sqrt(max(p * (1 - p), 1e-12) / SHOTS)
    return abs(measured - p) <= k * sigma + 1e-12


def chi2_pvalue(counts, theory):
    from scipy.stats import chi2

    exp = theory * SHOTS
    big = exp >= 5
    obs = np.append(counts[big], counts[~big].sum())
    exp = np.append(exp[big], exp[~big].sum())
    keep = exp > 0
    stat = float(np.sum((obs[keep] - exp[keep]) ** 2 / exp[keep]))
    return float(chi2.sf(stat, keep.sum() - 1))


def test_8x8_all_eigenstates_sampled(h8):
    U = exact_unitary(h8["H"], 0.6)
    for j, (_, l_ref, p_ref, e_peak_ref, e_nb_ref) in enumerate(TABLE_8x8):
        counts = sample(h8["V"][:, j], U, 5, seed=SEED + j)
        est = pu.compute_estimates(counts, 0.6, h8["h_I"])
        assert est["peak_l"] == l_ref
        assert within_noise(counts[l_ref] / SHOTS, p_ref)
        assert est["peak"]["energy"] == pytest.approx(e_peak_ref, abs=5e-6)
        assert est["neighbour_mean"]["energy"] == pytest.approx(e_nb_ref, abs=0.02)
        assert est["fit"]["energy"] == pytest.approx(h8["E"][j], abs=0.01)


@pytest.mark.parametrize("m,tau,l_ref,e_ref", [
    (5, 0.6, 5, -1.63625),
    (8, 0.6, 40, -1.63625),
    (10, 0.6, 159, -1.62602),
    (7, 3.5, 116, -1.62690),
    (7, 5.0, 38, -0.37306),
])
def test_h2_sampled(h2, m, tau, l_ref, e_ref):
    psi = basis_state("0101")
    counts = sample(psi, exact_unitary(h2["H"], tau), m)
    theory = theory_for(h2["E"], h2["V"], psi, tau, m)
    est = pu.compute_estimates(counts, tau, h2["h_I"], nuc_energy=h2["nuc"])
    assert est["peak_l"] == l_ref
    assert within_noise(counts[l_ref] / SHOTS, theory[l_ref])
    assert est["peak"]["energy"] == pytest.approx(e_ref, abs=5e-5)
    # the whole distribution agrees with the theory: chi-square on bins with >= 5 expected
    # counts, the rare outcomes pooled into one bin (Gaussian errors do not hold there)
    assert chi2_pvalue(counts, theory) > 1e-3


def test_8x8_evec5_peak(h8):
    counts = sample(h8["V"][:, 5], exact_unitary(h8["H"], 0.6), 5)
    assert int(np.argmax(counts)) == 14


def test_8x8_superposition_sampled(h8):
    psi = pu.psi_from_eigenvectors([0.5, 1.0], [0, 3], h8["V"])
    counts = sample(psi, exact_unitary(h8["H"], 0.6), 4)
    assert int(np.argmax(counts)) == 10
    assert within_noise(counts[10] / SHOTS, 0.769)


@pytest.mark.parametrize("tau,r,e_ref", [(0.6, 1, -1.62915), (0.6, 3, -1.63020), (3.5, 1, -1.57520)])
def test_trotter_effective_energy(h2, tau, r, e_ref, capsys):
    U_T = trotterize_unitary_from_terms(h2["qh"], t=tau, steps=r)
    assert "unitary check" in capsys.readouterr().out
    diag = pu.trotter_diagnostics(U_T, exact_unitary(h2["H"], tau), h2["V"][:, [0]], tau, h2["h_I"])
    assert diag["effective_energy"] == pytest.approx(e_ref, abs=5e-6)
    assert diag["unitarity_error_spectral"] < 1e-12


def test_power_modes_same_distribution(h8):
    """matrix and repeat give the same exact distribution (m = 4), which is the theory."""
    U = exact_unitary(h8["H"], 0.6)
    psi = pu.psi_from_eigenvectors([0.5, 1.0], [0, 3], h8["V"])
    probs = {}
    for mode in ("matrix", "repeat"):
        sv = Statevector(build_qpe_circuit(psi, U, 4, power_mode=mode, measure=False))
        probs[mode] = sv.probabilities(list(range(4)))
    assert np.allclose(probs["matrix"], probs["repeat"], atol=1e-10)
    assert np.allclose(probs["matrix"], theory_for(h8["E"], h8["V"], psi, 0.6, 4), atol=1e-10)


def test_power_modes_same_distribution_h2(h2):
    """Same check on 4 target qubits (ordering of the controlled matrix)."""
    U = exact_unitary(h2["H"], 0.6)
    psi = pu.psi_from_bitstrings(["0101", "1001"])
    sv = {mode: Statevector(build_qpe_circuit(psi, U, 4, power_mode=mode, measure=False)).probabilities(list(range(4)))
          for mode in ("matrix", "repeat")}
    assert np.allclose(sv["matrix"], sv["repeat"], atol=1e-10)


def test_same_seed_same_counts(h2):
    U = exact_unitary(h2["H"], 0.6)
    psi = pu.psi_from_bitstrings(["0101", "1001"])
    a = sample(psi, U, 5, seed=42)
    b = sample(psi, U, 5, seed=42)
    c = sample(psi, U, 5, seed=43)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
