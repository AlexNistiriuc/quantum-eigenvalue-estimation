# qpe_runner.py
#
# Notation (thesis): m control qubits ("n" here), t target qubits ("m" here),
# U = U(tau) = exp(-i H tau / hbar).

import numpy as np
import qiskit as qk
import warnings
from typing import Optional, Tuple
from qiskit.circuit.library import UnitaryGate, QFT, StatePreparation
from qiskit_aer import AerSimulator

POWER_MODES = ("matrix", "repeat")


def simulator(qc: qk.QuantumCircuit,
              shots: int,
              seed: Optional[int] = None,
              ) -> dict:
    """
    Simulate the circuit and return measurement counts.

    Args:
        qc: qiskit.QuantumCircuit, the addressed quantum circuit
        shots: int
        seed: int or None, used both for transpilation and simulation

    Return:
        counts: dict {bitstring: counts}
    """

    simulator = AerSimulator(seed_simulator=seed) if seed is not None else AerSimulator()
    transpiled_qc = qk.transpile(qc, simulator, seed_transpiler=seed)
    run_kwargs = {"shots": shots}
    if seed is not None:
        run_kwargs["seed_simulator"] = seed
    job = simulator.run(transpiled_qc, **run_kwargs)
    result = job.result()
    return result.get_counts()


def controlled_matrix(V: np.ndarray) -> np.ndarray:
    """Matrix of controlled-V for the qubit list [target_0, ..., target_{t-1}, control].

    Qiskit is little-endian: the last qubit of the list is the most significant
    bit of the matrix index, so control = 0 is the top-left block (identity)
    and control = 1 the bottom-right block (V).
    """
    d = V.shape[0]
    CV = np.zeros((2 * d, 2 * d), dtype=np.complex128)
    CV[:d, :d] = np.eye(d)
    CV[d:, d:] = V
    return CV


def build_qpe_circuit(psi_vector: np.ndarray,
                      U: np.ndarray,
                      n: int,
                      power_mode: str = "matrix",
                      measure: bool = True,
                      ) -> qk.QuantumCircuit:
    """
    Args:
        psi_vector: numpy.array, the initial state psi (eigenstate or superposition)
        U: numpy.ndarray unitary (d x d), the unitary operation
        n: int, accuracy, number of phase registers (m in the thesis)
        power_mode: "matrix" -> one controlled-U^(2^k) gate per control qubit,
                    "repeat" -> 2^k controlled-U gates per control qubit
        measure: add the classical register and the final measurement
    """
    if power_mode not in POWER_MODES:
        raise ValueError(f"power_mode must be one of {POWER_MODES}, got {power_mode!r}")

    # local variables
    m = int(np.ceil(np.log2(len(U))))   # number of state registers (t in the thesis)

    # create the registers
    phase_reg = qk.QuantumRegister(n, "phase")              # initial phase registers, set in |0>
    state_reg = qk.QuantumRegister(m, "state")              # state registers set in |0>
    if measure:
        c_reg = qk.ClassicalRegister(n, 'c')                # classical register
        qc = qk.QuantumCircuit(phase_reg, state_reg, c_reg) # quantum circuit
    else:
        qc = qk.QuantumCircuit(phase_reg, state_reg)

    # initialize the state register as psi
    # Defensive normalization: Qiskit requires the statevector to be normalized
    psi_vector = np.asarray(psi_vector, dtype=np.complex128)
    norm = np.linalg.norm(psi_vector)
    if norm == 0:
        raise ValueError("Provided psi vector has zero norm")
    # If norm differs from 1 beyond a tiny tolerance, normalize and warn
    if not np.isclose(norm, 1.0, atol=1e-12):
        warnings.warn(f"psi_vector is not normalized (norm={norm}). Normalizing before state preparation.")
        print(f"Original psi_vector: {psi_vector}")
        psi_vector = psi_vector / norm
        print(f"Normalized psi_vector: {psi_vector}")

    # StatePreparation instead of initialize: initialize starts with a reset,
    # which forces the simulator to re-run the whole evolution for every shot.
    qc.append(StatePreparation(psi_vector, label='psi'), state_reg)

    # put an Hadamard's gate on each phase register
    qc.h(phase_reg)
    qc.barrier()

    # Phase kickback: the k-th control qubit drives U^(2^k) on the state register.
    # On an eigenstate U|u> = e^{2 pi i phi}|u>, so the control picks up the
    # relative phase e^{2 pi i 2^k phi} between |0> and |1>, while |u> is unchanged.
    if power_mode == "repeat":
        # 2^k controlled-U gates on the state_reg, controlled by the k-th phase_reg
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            U_gate = UnitaryGate(U, label='U')
        for k in range(n):
            number_of_gates = 2**k                                      # 2^k gates
            for i in range(number_of_gates):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    qc.append(U_gate.control(1), [phase_reg[k]] + list(state_reg))
    else:
        # one controlled-U^(2^k) gate per control qubit, U^(2^k) by repeated squaring
        U_pow = np.asarray(U, dtype=np.complex128)
        for k in range(n):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                CU_gate = UnitaryGate(controlled_matrix(U_pow), label=f'c-U^{2**k}')
            qc.append(CU_gate, list(state_reg) + [phase_reg[k]])
            U_pow = U_pow @ U_pow

    qc.barrier()

    # inverse quantum Fourier transform: maps sum_y e^{2 pi i phi y}|y> to |N phi>
    iqft = QFT(n, inverse=True)
    qc.append(iqft, phase_reg)
    qc.barrier()

    # put measure block on phase_registers
    if measure:
        qc.measure(phase_reg, c_reg)
    return qc


def run_qpe(psi_vector: np.array,
            U: np.ndarray,
            n: int,
            shots: int,
            power_mode: str = "matrix",
            seed: Optional[int] = None,
            ) -> Tuple[dict, qk.QuantumCircuit]:
    """
    Args:
        psi_vector: numpy.array, the initial eigenstate psi (or a superposition)
        U: numpy.ndarray unitary (d x d), the unitary operation
        n: int, accuracy, number of phase registers
        shots: int, number of measurements
        power_mode: "matrix" (default) or "repeat"
        seed: int or None, for reproducible transpilation and sampling
    """
    qc = build_qpe_circuit(psi_vector, U, n, power_mode=power_mode, measure=True)

    # simulations
    counts = simulator(qc, shots=shots, seed=seed)

    return counts, qc
