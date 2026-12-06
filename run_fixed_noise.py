"""Ideal VQE training followed by fixed-angle gate-noise evaluation."""
import argparse, csv, json, platform, time
import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector
import qiskit, qiskit_aer, scipy
from model import (ROOT, EDGES, SEEDS, CAP, H, E0, NUMBER, SECTOR,
                   circuit, validate, backend, density, metrics)

BUDGETS=[12,18,24,30,36,48]
KINDS=['standard','conserving']
P1=.0005
P2=.005
RESULTS=ROOT/'results/fixed_noise_depth'

def read(name):
    p=RESULTS/name
    if not p.exists():return []
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def write(name,rows):
    if not rows:return
    p=RESULTS/name
    temp=p.with_suffix('.tmp')
    with temp.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    temp.replace(p)

def key(row):return int(row['budget']),row['design'],int(row['seed'])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rerun',action='store_true',help='Recompute all ideal optimizations instead of using saved final records.')
    args=parser.parse_args()
    RESULTS.mkdir(parents=True,exist_ok=True)
    ideal=[] if args.rerun else read('ideal_trials.csv')
    traces=[] if args.rerun else read('ideal_traces.csv')
    reused_keys=[list(key(r)) for r in ideal]
    records={key(r):r for r in ideal}
    noisy=[];checks=[];sim=backend(P1,P2)
    for budget in BUDGETS:
        for kind in KINDS:
            q=circuit(kind,budget)
            for seed in SEEDS:
                identity=(budget,kind,seed)
                if identity not in records:
                    initial=np.random.default_rng(seed).normal(0,.5,q.num_parameters)
                    best=np.inf;best_x=None;evaluations=0;trial_trace=[]
                    def objective(x):
                        nonlocal best,best_x,evaluations
                        psi=Statevector.from_instruction(q.assign_parameters(x)).data
                        error=float(np.vdot(psi,H@psi).real)-E0
                        evaluations+=1
                        if error<best:best=error;best_x=x.copy()
                        trial_trace.append(dict(budget=budget,design=kind,seed=seed,
                            evaluation=evaluations,best_error_J=best,current_error_J=error))
                        return error
                    result=minimize(objective,initial,method='COBYLA',
                        options={'maxiter':CAP,'tol':1e-6,'rhobeg':.5})
                    assert evaluations==result.nfev<=CAP
                    compiled=validate(q,best_x,budget)
                    m=metrics(Statevector.from_instruction(q.assign_parameters(best_x)).data)
                    row=dict(budget=budget,design=kind,seed=seed,parameters=q.num_parameters,
                        evaluations=evaluations,u_count=compiled.count_ops()['u'],
                        compiled_depth=compiled.depth(),**m,best_angles=json.dumps(best_x.tolist()))
                    records[identity]=row;ideal.append(row);traces.extend(trial_trace)
                    write('ideal_trials.csv',ideal);write('ideal_traces.csv',traces)
                row=records[identity]
                angles=np.array(json.loads(row['best_angles']))
                compiled=validate(q,angles,budget)
                psi=Statevector.from_instruction(q.assign_parameters(angles)).data
                ideal_metrics=metrics(psi)
                np.testing.assert_allclose(ideal_metrics['energy_J'],float(row['energy_J']),atol=1e-9)
                expected_trace=[r for r in traces if key(r)==identity]
                assert len(expected_trace)==int(row['evaluations'])<=CAP
                # The same compiled circuit and angles are used for the noisy evaluation.
                rho=density(compiled,sim)
                assert abs(np.trace(rho)-1)<1e-10
                assert np.linalg.norm(rho-rho.conj().T)<1e-10
                assert np.linalg.eigvalsh(rho)[0]>-1e-10
                noisy_metrics=metrics(rho)
                assert noisy_metrics['error_J']>=-1e-10
                noisy.append(dict(budget=budget,design=kind,seed=seed,p1=P1,p2=P2,
                    parameters=q.num_parameters,ideal_evaluations=int(row['evaluations']),
                    cnot_count=compiled.count_ops()['cx'],u_count=compiled.count_ops()['u'],
                    compiled_depth=compiled.depth(),ideal_energy_J=ideal_metrics['energy_J'],
                    ideal_relative_error=ideal_metrics['relative_error'],**noisy_metrics,
                    noise_penalty_J=noisy_metrics['energy_J']-ideal_metrics['energy_J'],
                    best_angles=json.dumps(angles.tolist())))
                # Check that the noisy engine at zero noise recovers the ideal value.
                zero=metrics(density(compiled,backend(0,0)))
                delta=abs(zero['energy_J']-ideal_metrics['energy_J'])
                assert delta<1e-9
                checks.append(dict(budget=budget,design=kind,seed=seed,cnot_count=budget,
                    zero_noise_energy_difference=delta,trace_length=len(expected_trace),
                    fixed_ideal_angles=True))
                write('fixed_noise_trials.csv',noisy)
                print(f'{budget:2d} CX {kind:10s} seed={seed} evals={int(row["evaluations"])} '
                      f'ideal={100*ideal_metrics["relative_error"]:.3f}% '
                      f'noisy={100*noisy_metrics["relative_error"]:.3f}%',flush=True)
    summary=[]
    for budget in BUDGETS:
        for kind in KINDS:
            group=[r for r in noisy if r['budget']==budget and r['design']==kind]
            assert len(group)==3
            out=dict(budget=budget,design=kind,trials=3,parameters=group[0]['parameters'],
                     cnot_count=budget,u_count=group[0]['u_count'],compiled_depth=group[0]['compiled_depth'])
            for col in ['ideal_relative_error','relative_error','noise_penalty_J','sector_weight','ground_fidelity']:
                values=[r[col] for r in group]
                for stat,fn in [('median',np.median),('min',np.min),('max',np.max)]:
                    out[f'{col}_{stat}']=float(fn(values))
            out['ideal_relative_error_percent']=100*out['ideal_relative_error_median']
            out['noisy_relative_error_percent']=100*out['relative_error_median']
            summary.append(out)
    write('summary.csv',summary)
    assert len(noisy)==36 and len(ideal)==36
    settings=dict(budgets=BUDGETS,designs=KINDS,seeds=SEEDS,qubits=6,edges=EDGES,
        delta=1.5,initial_ones=[1,3,5],exact_ground_energy_J=E0,
        optimizer='COBYLA',energy_evaluation_cap=CAP,tol=1e-6,rhobeg=.5,
        initial_distribution='Normal(0,0.5 rad)',cnot_depolarization=P2,
        single_qubit_depolarization=P1,basis=['u','cx'],optimization_level=3,
        seed_transpiler=520,noise_evaluation='Final best ideal-trained parameters frozen; no noisy reoptimization',
        initial_records_reused=reused_keys,summary_statistic='Median of three independent ideal optimizations',
        deterministic_noise_simulation='Density matrix; no measurement shots or shot-noise sampling',
        versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                      qiskit=qiskit.__version__,qiskit_aer=qiskit_aer.__version__))
    (RESULTS/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    (RESULTS/'validation.json').write_text(json.dumps(dict(trials=len(noisy),checks=checks,
        exact_cnot_budgets=True,unitary_equivalence=True,all_density_matrices_valid=True,
        all_parameters_frozen=True),indent=2),encoding='utf-8')
    print('COMPLETED 36 final fixed-noise trials',flush=True)

if __name__=='__main__':main()
