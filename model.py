"""Final six-qubit XXZ model and the two circuit families used in the report."""
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit,transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import XXPlusYYGate
from qiskit.quantum_info import SparsePauliOp,Statevector,Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel,depolarizing_error

ROOT=Path(__file__).resolve().parent
EDGES=[(0,1),(4,5),(1,2),(3,4),(0,3),(1,4),(2,5)]
PAIRS=[[(0,1),(2,5),(3,4)],[(0,3),(1,2),(4,5)]]
SEEDS=[520,521,522]
CAP=150
H=SparsePauliOp.from_sparse_list([(a*2,[i,j],c) for i,j in EDGES for a,c in [('X',1),('Y',1),('Z',1.5)]],num_qubits=6).to_matrix()
EIGENVALUES,EIGENVECTORS=np.linalg.eigh(H)
E0=float(EIGENVALUES[0]);GROUND=EIGENVECTORS[:,0]
NUMBER=np.diag([i.bit_count() for i in range(64)])
SECTOR=np.array([i.bit_count()==3 for i in range(64)])
assert np.linalg.norm(H@NUMBER-NUMBER@H)<1e-12
assert np.linalg.norm(GROUND[~SECTOR])<1e-12

def circuit(kind,budget):
    assert budget in [6,12,18,24,30,36,48]
    L=budget//6
    p=ParameterVector('t',12*L-3 if kind=='standard' else 3*L)
    q=QuantumCircuit(6,name=f'{kind}_{budget}cx')
    q.x([1,3,5])
    if kind=='standard':
        j=0
        for k in range(2*L):
            for wire in ([0,2,3] if k==0 else range(6)):
                q.ry(p[j],wire);j+=1
            for a,b in PAIRS[k%2]: q.cx(a,b)
        assert j==len(p)
    else:
        assert kind=='conserving'
        pairs=[pair for k in range(L) for pair in PAIRS[k%2]]
        order=list(range(3)) if L==1 else [0,4,1,5,2,3]+list(range(6,len(pairs)))
        for j in order: q.append(XXPlusYYGate(p[j],beta=np.pi/2),pairs[j])
    return q

def compile_circuit(q,x):
    c=transpile(q.assign_parameters(x),basis_gates=['u','cx'],optimization_level=3,seed_transpiler=520)
    allowed={tuple(sorted(e)) for e in EDGES}
    for inst in c.data:
        if inst.operation.name=='cx':
            assert tuple(sorted(c.find_bit(w).index for w in inst.qubits)) in allowed
    return c

def backend(p1,p2):
    noise=NoiseModel()
    if p1: noise.add_all_qubit_quantum_error(depolarizing_error(p1,1),'u')
    if p2: noise.add_all_qubit_quantum_error(depolarizing_error(p2,2),'cx')
    return AerSimulator(method='density_matrix',noise_model=noise,max_parallel_threads=1,max_parallel_experiments=1)

def density(compiled,sim):
    q=compiled.copy();q.save_density_matrix()
    return np.asarray(sim.run(q,shots=1).result().data(0)['density_matrix'])

def metrics(rho):
    if rho.ndim==1: rho=np.outer(rho,rho.conj())
    energy=float(np.trace(rho@H).real)
    weight=float(np.diag(rho).real[SECTOR].sum())
    return dict(energy_J=energy,error_J=energy-E0,relative_error=(energy-E0)/abs(E0),
                sector_weight=weight,ground_fidelity=float(np.vdot(GROUND,rho@GROUND).real))

def validate(q,x,budget):
    c=compile_circuit(q,x)
    assert c.count_ops()['cx']==budget
    assert Operator(c).equiv(Operator(q.assign_parameters(x)),atol=1e-9)
    state=Statevector.from_instruction(q.assign_parameters(x)).data
    if q.name.startswith('conserving'): assert abs(np.sum(abs(state[SECTOR])**2)-1)<1e-12
    return c
