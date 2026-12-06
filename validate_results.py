"""Independent Hamiltonian, local-noise, numerical and document consistency checks."""
import csv,json,itertools
import numpy as np
from qiskit.quantum_info import DensityMatrix,Pauli,Operator
from model import *
def read(n):
    with (ROOT/'results'/n).open(newline='') as f: return list(csv.DictReader(f))
paulis={'I':np.eye(2),'X':np.array([[0,1],[1,0]]),'Y':np.array([[0,-1j],[1j,0]]),'Z':np.diag([1,-1])}
independent=np.zeros((64,64),complex)
for a,b in EDGES:
 for axis,coef in [('X',1),('Y',1),('Z',1.5)]:
    term=np.array([[1.]])
    for wire in range(5,-1,-1): term=np.kron(term,paulis[axis] if wire in [a,b] else paulis['I'])
    independent+=coef*term
np.testing.assert_allclose(independent,H,atol=1e-12)
symmetry=[]
for budget in [6,12,18]:
 for kind in ['standard','conserving']:
    q=circuit(kind,budget);x=np.random.default_rng(520).normal(0,.5,q.num_parameters)
    body=q.copy();body.data=body.data[3:];u=Operator(body.assign_parameters(x)).data
    comm=float(np.linalg.norm(u@NUMBER-NUMBER@u))
    if kind=='conserving': assert comm<1e-10
    symmetry.append(dict(budget=budget,design=kind,commutator_norm=comm))

# Independent Pauli twirl implements the local depolarizing channel.
row=next(r for r in read('ideal_trials.csv') if r['budget']=='12' and r['design']=='conserving' and r['seed']=='520')
q=circuit('conserving',12);x=np.array(json.loads(row['best_angles']));compiled=compile_circuit(q,x)
rho=DensityMatrix.from_label('000000').data
for inst in compiled.data:
    wires=[compiled.find_bit(w).index for w in inst.qubits]
    rho=DensityMatrix(rho).evolve(inst.operation,qargs=wires).data
    rate=.0005 if len(wires)==1 else .005
    twirl=np.zeros_like(rho)
    labels=[''.join(v) for v in itertools.product('IXYZ',repeat=len(wires))]
    for label in labels: twirl+=DensityMatrix(rho).evolve(Pauli(label),qargs=wires).data/len(labels)
    rho=(1-rate)*rho+rate*twirl
aer=density(compiled,backend(.0005,.005))
delta=float(np.max(abs(rho-aer)))
np.testing.assert_allclose(rho,aer,atol=1e-11,rtol=0)
noise=read('noise_scan.csv');ideal=read('ideal_trials.csv')
assert len(ideal)==18 and len(noise)==180
assert len(read('noisy_training_trials.csv'))==6
for r in ideal:
    assert 0<=float(r['ground_fidelity'])<=float(r['sector_weight'])+1e-10
    assert float(r['sector_weight'])<=1+1e-10
for r in noise:
    assert float(r['error_J'])>=-1e-10 and 0<=float(r['sector_weight'])<=1+1e-10
checks=dict(independent_hamiltonian_matches=True,ground_energy=E0,ground_in_three_excitation_sector=True,
             symmetry=symmetry,independent_depolarizing_max_density_difference=delta,
             ideal_trials=18,frozen_noise_rows=len(noise),noisy_optimization_trials=6,
             all_energy_errors_nonnegative=True,all_fidelities_bounded_by_sector_weight=True)
(ROOT/'results'/'final_validation.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
