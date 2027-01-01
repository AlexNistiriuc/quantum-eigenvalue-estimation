import numpy as np

def eigendecompose(H: np.ndarray):
    # Hermitian H: eigh gives real eigenvalues (ascending) and orthonormal eigenvectors (columns of V)
    E, V = np.linalg.eigh(H)
    return E, V

def unitary_eigenphases(U: np.ndarray):
    # U eigen-decomposition and phases phi in [0,1); U is not Hermitian, so eig is used here
    evals, evecs = np.linalg.eig(U)
    # angle -> phi
    phis = (np.angle(evals) / (2*np.pi)) % 1.0
    return phis, evecs
