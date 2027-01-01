from common import *
from functools import reduce
import qiskit as qk, time
from qiskit.quantum_info import Operator
from qpe.qpe_code.run_from_molecule import build_h_from_qubit_hamiltonian, trotterize_unitary_from_terms
import io, contextlib
D=json.load(open(REPO/"molecules/H2_sto-3g_qubit_hamiltonian.json"));QH=D['qubit_hamiltonian'];H2=build_h_from_qubit_hamiltonian(QH);E2,V2=np.linalg.eigh(H2);HI2=pu.identity_coefficient(QH);L2=pu.pauli_lambda(QH);NUC=D['nuc_energy'];S=10000
names=('peak','global_mean','neighbour_mean','fit')
def bits(*b):
    return pu.psi_from_bitstrings(list(b))
def UT(t,r):
    with contextlib.redirect_stdout(io.StringIO()):return trotterize_unitary_from_terms(QH,t=t,steps=r)
def many(U,psi,t,m,seeds,Eref=E2[0]):
    o={k:[] for k in names};P=[]
    for sd in seeds:
        c=sample(psi,U,m,S,sd);e=pu.compute_estimates(c,t,HI2,E_ref=Eref);P.append(c.max()/S)
        for k in names:o[k].append(1000*e[k]['error'])
    return {k:dict(rms=float(np.sqrt(np.mean(np.square(v)))),max=float(np.max(np.abs(v))),mean=float(np.mean(v))) for k,v in o.items()},float(np.mean(P)),e['peak_l']
def trotter_step_circuit(t,r,control=True):
    """one (controlled) Trotter step; qubits 0..3 target, 4 control. Only the rotations are controlled."""
    qc=qk.QuantumCircuit(5)
    for s,h in QH.items():
        idx=[(3-i,p) for i,p in enumerate(s) if p!='I'];a=2*h*t/r
        if not idx: qc.p(-h*t/r,4);continue
        for q,p in idx:
            if p=='X':qc.h(q)
            if p=='Y':qc.sdg(q);qc.h(q)
        qs=[q for q,_ in idx]
        for x,y in zip(qs,qs[1:]):qc.cx(x,y)
        qc.crz(a,4,qs[-1])
        for x,y in reversed(list(zip(qs,qs[1:]))):qc.cx(x,y)
        for q,p in idx:
            if p=='X':qc.h(q)
            if p=='Y':qc.h(q);qc.s(q)
    return qc
