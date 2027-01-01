import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

warnings.filterwarnings("ignore", category=DeprecationWarning)

from qpe.qpe_code import phase_utils as pu  # noqa: E402
from qpe.qpe_code.run_from_molecule import build_h_from_qubit_hamiltonian  # noqa: E402

SHOTS = 10000
SEED = 1234


def _load(name):
    with open(REPO_ROOT / "molecules" / name, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def h8():
    """8x8 example: H, eigenpairs, h_I, L."""
    H = np.array(_load("Hamiltonian_8x8_example.json")["H"], dtype=float)
    E, V = np.linalg.eigh(H)
    h_I = float(np.trace(H)) / H.shape[0]
    L = pu.pauli_lambda(pu.pauli_terms_from_matrix(H))
    return {"H": H, "E": E, "V": V, "h_I": h_I, "L": L}


@pytest.fixture(scope="session")
def h2():
    """H2 sto-3g: Pauli strings, H, eigenpairs, h_I, L, nuc_energy."""
    data = _load("H2_sto-3g_qubit_hamiltonian.json")
    qh = data["qubit_hamiltonian"]
    H = build_h_from_qubit_hamiltonian(qh)
    E, V = np.linalg.eigh(H)
    return {"data": data, "qh": qh, "H": H, "E": E, "V": V,
            "h_I": pu.identity_coefficient(qh), "L": pu.pauli_lambda(qh), "nuc": data["nuc_energy"]}


@pytest.fixture(scope="session")
def lih8():
    return _load("LiH_sto-3g_qubit_hamiltonian_lighter.json")


def basis_state(bits):
    psi = np.zeros(2 ** len(bits), dtype=np.complex128)
    psi[int(bits, 2)] = 1.0
    return psi


def exact_unitary(H, tau, hbar=1.0):
    return expm(-1j * np.asarray(H) * tau / hbar)


def theory_for(E, V, psi, tau, m, hbar=1.0):
    weights = np.abs(V.conj().T @ psi) ** 2
    return pu.theoretical_distribution(pu.energy_to_phase(E, tau, hbar), weights, 2 ** m)
