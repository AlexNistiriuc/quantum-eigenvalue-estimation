"""--run-all-eigenstates with --seed S uses S + k for eigenstate k and stores it in the JSON."""

import json

import numpy as np
import pytest

from conftest import REPO_ROOT, exact_unitary
from qpe.qpe_code import phase_utils as pu
from qpe.qpe_code import run_from_hamiltonian
from qpe.qpe_code.qpe_runner import run_qpe

INPUT = str(REPO_ROOT / "molecules" / "Hamiltonian_8x8_example.json")


def _run_all(tmp_path, monkeypatch, extra):
    # results go to tmp_path/qpe/qpe_results/... instead of the repository
    monkeypatch.setattr(run_from_hamiltonian, "REPO_ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    run_from_hamiltonian.main([INPUT, "--run-all-eigenstates", "--n", "3", "--shots", "300"] + extra)
    (json_path,) = (tmp_path / "qpe" / "qpe_results" / "Hamiltonian_8x8_example").glob("*_run.json")
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)


def test_eigenstate_seed():
    assert pu.eigenstate_seed(None, 3) is None
    assert pu.eigenstate_seed(10, 3) == 13


def test_run_all_uses_seed_plus_k(tmp_path, monkeypatch, h8):
    record = _run_all(tmp_path, monkeypatch, ["--seed", "10"])
    entries = record["eigenstates"]
    assert [e["seed"] for e in entries] == [10 + k for k in range(8)]
    U = exact_unitary(h8["H"], 0.6)
    for k in (0, 5):  # the stored counts are exactly those of seed S + k
        counts, _ = run_qpe(h8["V"][:, k], U, n=3, shots=300, seed=10 + k)
        assert entries[k]["counts"] == pu.counts_to_array(counts, 3).tolist()


def test_run_all_without_seed_is_unchanged(tmp_path, monkeypatch):
    record = _run_all(tmp_path, monkeypatch, [])
    assert record["seed"] is None
    assert all(e["seed"] is None for e in record["eigenstates"])
