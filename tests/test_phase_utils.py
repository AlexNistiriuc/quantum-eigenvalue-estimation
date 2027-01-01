"""Reference values that follow from the formulas alone (no sampling)."""

import numpy as np
import pytest

from conftest import basis_state, theory_for
from qpe.qpe_code import phase_utils as pu

# (E exact, peak l, P(peak), E from peak, neighbour mean) for the 8x8, tau = 0.6, m = 5
TABLE_8x8 = [
    (0.959838, 29, 0.985, 0.98175, 0.98126),
    (1.955315, 26, 0.998, 1.96350, 1.96347),
    (3.074431, 23, 0.582, 2.94524, 3.02972),
    (4.000264, 20, 0.846, 3.92699, 3.94453),
    (4.971280, 17, 0.886, 4.90874, 4.91979),
    (6.028721, 14, 0.535, 5.89049, 5.99071),
    (7.000200, 11, 0.588, 6.87223, 6.95468),
    (8.009951, 8, 0.444, 7.85398, 7.98771),
]


# ---------------------------------------------------------------- A1

@pytest.mark.parametrize("tau", [0.6, 1.0, 3.5])
def test_roundtrip_energy_phase_energy_h2(h2, tau):
    lo, hi, _ = pu.energy_window(tau, h2["h_I"])
    for E in h2["E"]:
        if lo <= E < hi:
            assert pu.phase_to_energy(pu.energy_to_phase(E, tau), tau, h2["h_I"]) == pytest.approx(E, abs=1e-10)


@pytest.mark.parametrize("tau", [0.3, 0.6, 0.72])
def test_roundtrip_energy_phase_energy_8x8(h8, tau):
    for E in h8["E"]:
        assert pu.phase_to_energy(pu.energy_to_phase(E, tau), tau, h8["h_I"]) == pytest.approx(E, abs=1e-10)


def test_phase_rounding_to_one_becomes_zero():
    assert pu.fmt_phase(1.0 - 1e-9) == "0.0000"
    assert pu.clean_phase(1.0) == 0.0


# ---------------------------------------------------------------- 5: limits

def test_limits_h2(h2):
    assert h2["h_I"] == pytest.approx(-0.856785, abs=1e-6)
    assert h2["L"] == pytest.approx(1.575028, abs=1e-6)
    assert pu.tau_safe_limit(h2["L"]) == pytest.approx(1.9946, abs=1e-4)
    assert pu.auto_tau(h2["L"]) == pytest.approx(1.8949, abs=1e-4)


def test_limits_8x8(h8):
    assert h8["h_I"] == pytest.approx(4.5)
    assert h8["L"] == pytest.approx(4.1, abs=1e-9)
    assert pu.tau_safe_limit(h8["L"]) == pytest.approx(0.7662, abs=1e-4)
    assert pu.auto_tau(h8["L"]) == pytest.approx(0.7279, abs=1e-4)


# ---------------------------------------------------------------- 1: 8x8 table on the exact distribution

@pytest.mark.parametrize("j", range(8))
def test_8x8_reference_table_theory(h8, j):
    E_ex, l_ref, p_ref, e_peak_ref, e_nb_ref = TABLE_8x8[j]
    assert h8["E"][j] == pytest.approx(E_ex, abs=1e-6)
    dist = theory_for(h8["E"], h8["V"], h8["V"][:, j], 0.6, 5)
    est = pu.compute_estimates(dist * 1e6, 0.6, h8["h_I"])
    assert est["peak_l"] == l_ref
    assert dist[l_ref] == pytest.approx(p_ref, abs=5e-4)
    assert est["peak"]["energy"] == pytest.approx(e_peak_ref, abs=5e-6)
    assert est["neighbour_mean"]["energy"] == pytest.approx(e_nb_ref, abs=5e-6)
    # the fit on the exact distribution gives the exact energy
    assert est["fit"]["energy"] == pytest.approx(h8["E"][j], abs=1e-6)


# ---------------------------------------------------------------- 2: H2, tau = 0.6, state 0101

def test_h2_hartree_fock_and_energies(h2):
    d = h2["data"]
    bits, warn = pu.hf_bitstring(4, d["n_orbs"], d["n_elec"])
    assert warn is None and bits == "0101"
    w = np.abs(h2["V"][:, 0].conj() @ basis_state("0101")) ** 2
    assert w == pytest.approx(0.9693, abs=1e-4)
    assert h2["E"][0] == pytest.approx(-1.630328, abs=1e-6)
    assert h2["nuc"] == pytest.approx(0.529177, abs=1e-6)
    assert h2["E"][0] + h2["nuc"] == pytest.approx(-1.101150, abs=1e-6)


@pytest.mark.parametrize("m,l_ref,p_ref,e_ref,fit_ref", [
    (5, 5, 0.968, -1.63625, -1.6248),
    (8, 40, 0.904, -1.63625, -1.63033),
    (10, 159, 0.520, -1.62602, -1.63033),
])
def test_h2_tau06_theory(h2, m, l_ref, p_ref, e_ref, fit_ref):
    dist = theory_for(h2["E"], h2["V"], basis_state("0101"), 0.6, m)
    est = pu.compute_estimates(dist * 1e6, 0.6, h2["h_I"], nuc_energy=h2["nuc"])
    assert est["peak_l"] == l_ref
    assert dist[l_ref] == pytest.approx(p_ref, abs=5e-4)
    assert est["peak"]["energy"] == pytest.approx(e_ref, abs=5e-6)
    assert est["fit"]["energy"] == pytest.approx(fit_ref, abs=1e-4 if m == 5 else 5e-6)
    if m == 5:
        assert est["peak"]["total_energy"] == pytest.approx(-1.10707, abs=5e-6)


# ---------------------------------------------------------------- 3, 4: aliasing

def test_h2_tau35_theory_and_warning(h2):
    dist = theory_for(h2["E"], h2["V"], basis_state("0101"), 3.5, 7)
    est = pu.compute_estimates(dist * 1e6, 3.5, h2["h_I"])
    assert est["peak_l"] == 116
    assert est["peak"]["energy"] == pytest.approx(-1.62690, abs=5e-6)
    assert est["global_mean"]["energy"] == pytest.approx(-1.584, abs=5e-4)
    info = pu.aliasing_check(h2["E"], 3.5, h2["h_I"], h2["L"])
    assert not info["aliasing_guaranteed_absent"]
    assert info["eigenvalues_outside_window"] == []
    assert len(info["warnings"]) == 1


def test_h2_tau5_actual_aliasing(h2):
    dist = theory_for(h2["E"], h2["V"], basis_state("0101"), 5.0, 7)
    est = pu.compute_estimates(dist * 1e6, 5.0, h2["h_I"])
    assert est["peak_l"] == 38
    assert est["peak"]["energy"] == pytest.approx(-0.3731, abs=5e-5)
    info = pu.aliasing_check(h2["E"], 5.0, h2["h_I"], h2["L"])
    assert any("ALIASING" in w for w in info["warnings"])
    assert np.round(sorted(set(np.round(info["eigenvalues_outside_window"], 4))), 4).tolist() == [-1.6303, -0.0272, 0.0]


# ---------------------------------------------------------------- 6: sign

def test_sign_e1_expected_l(h2):
    assert pu.expected_l(h2["E"][1], 0.6, 32) == pytest.approx(3.90, abs=5e-3)


# ---------------------------------------------------------------- 8: superpositions

def test_8x8_superposition_m4_theory(h8):
    psi = pu.psi_from_eigenvectors([0.5, 1.0], [0, 3], h8["V"])
    dist = theory_for(h8["E"], h8["V"], psi, 0.6, 4)
    assert int(np.argmax(dist)) == 10
    assert dist[10] == pytest.approx(0.769, abs=5e-4)


def test_h2_psi_bits_weights(h2):
    psi = pu.psi_from_bitstrings(pu.parse_csv_bits("0101,1001", 4))
    levels = {round(lv["energy"], 4): lv["weight"] for lv in pu.eigen_levels(h2["E"], h2["V"], psi)
              if lv["weight"] > 1e-6}
    assert levels == pytest.approx({-1.6303: 0.4846, -1.275: 0.25, -0.8815: 0.25, -0.4901: 0.0154}, abs=1e-4)


# ---------------------------------------------------------------- 10: LiH HF

def test_lih_hartree_fock(lih8):
    n_qubits = len(next(iter(lih8["qubit_hamiltonian"])))
    bits, warn = pu.hf_bitstring(n_qubits, lih8["n_orbs"], lih8["n_elec"])
    assert n_qubits == 8 and warn is None and bits == "00110011"


def test_hf_warns_instead_of_guessing():
    assert pu.hf_bitstring(4, 2, 2)[0] is None
    assert pu.hf_bitstring(4, None, [1, 1])[0] is None


# ---------------------------------------------------------------- neighbour mean at the borders

@pytest.mark.parametrize("peak", [0, 31])
def test_neighbour_mean_at_borders(peak):
    N = 32
    counts = np.zeros(N, dtype=int)
    for off, c in zip(range(-2, 3), [10, 20, 100, 30, 5]):
        counts[(peak + off) % N] = c
    phi = pu.neighbour_phase(counts, peak, 2)
    expected = (peak + (-2 * 10 - 1 * 20 + 1 * 30 + 2 * 5) / 165) / N
    assert phi == pytest.approx(expected, abs=1e-12)
    assert abs(phi - peak / N) < 1 / N  # stays next to the peak instead of jumping across [0, 1)
