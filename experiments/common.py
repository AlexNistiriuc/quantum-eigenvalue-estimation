"""Shared setup for the thesis experiments (uses the functions of the repository)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.stats import chi2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from qpe.qpe_code import phase_utils as pu
from qpe.qpe_code.qpe_runner import run_qpe

OUT = Path(__file__).resolve().parent / "out"
BLUE, ORANGE, GREEN, VIOLET, INK, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#191919", "#8a8a8a"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                     "axes.axisbelow": True, "grid.color": "#eeeeee", "xtick.color": "#555555", "ytick.color": "#555555"})

H8 = np.array(json.load(open(REPO / "molecules/Hamiltonian_8x8_example.json"))["H"], dtype=float)
E8, V8 = np.linalg.eigh(H8)
HI8 = float(np.trace(H8)) / 8


def unitary(H, tau):
    return expm(-1j * np.asarray(H, complex) * tau)


def sample(psi, U, m, shots, seed):
    counts, _ = run_qpe(np.asarray(psi, complex), U, n=m, shots=shots, seed=seed)
    return pu.counts_to_array(counts, m)


def theory(E, V, psi, tau, m):
    return pu.theoretical_distribution(pu.energy_to_phase(E, tau), np.abs(V.conj().T @ psi) ** 2, 2 ** m)


def chi2_p(counts, q):
    """chi-square p-value, rare outcomes pooled until every bin expects at least 5 counts"""
    o = np.argsort(-q); ex, ob = q[o] * counts.sum(), counts[o].astype(float)
    k = int((ex >= 5).sum())
    ex, ob = np.r_[ex[:k], ex[k:].sum()], np.r_[ob[:k], ob[k:].sum()]
    if ex[-1] < 5:
        ex, ob = np.r_[ex[:-2], ex[-2:].sum()], np.r_[ob[:-2], ob[-2:].sum()]
    return float(chi2.sf(((ob - ex) ** 2 / ex).sum(), len(ex) - 1))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
