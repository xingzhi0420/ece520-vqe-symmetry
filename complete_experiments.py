"""Reuse accepted ideal results; perform two one-variable noise scans and six noisy VQE runs."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector
import qiskit,qiskit_aer,scipy
from model import *

RESULTS=ROOT/'results';RESULTS.mkdir(exist_ok=True,parents=True)
def read(p):
    with p.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))
def write(name,rows):
    with (RESULTS/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

# Use only the final accepted records supplied with this submission.
ideal=read(RESULTS/'ideal_trials.csv')
traces=read(RESULTS/'ideal_traces.csv')
compiled={};validations=[]
for row in ideal:
    for name in ['budget','seed','parameters','evaluations','u_count','compiled_depth']:
        row[name]=int(row[name])
    for name in ['energy_J','error_J','relative_error','sector_weight','ground_fidelity']:
        row[name]=float(row[name])
    budget=int(row['budget']);kind=row['design'];seed=int(row['seed'])
    q=circuit(kind,budget)
    x=np.array(json.loads(row['best_angles']))
    c=validate(q,x,budget)
    m=metrics(Statevector.from_instruction(q.assign_parameters(x)).data)
    np.testing.assert_allclose(m['error_J'],float(row['error_J']),atol=1e-10)
    compiled[budget,kind,seed]=c
    validations.append(dict(budget=budget,design=kind,seed=seed,
                            unitary_equivalent=True,allowed_edges=True,
                            native_cnot=c.count_ops()['cx'],energy_matches_record=True))
assert len(ideal)==18 and len(compiled)==18
write('validation.csv',validations)

noise=[];cache={}
def measure(budget,kind,seed,p1,p2):
    key=(budget,kind,seed,p1,p2)
    if key not in cache:
        rho=density(compiled[budget,kind,seed],backend(p1,p2))
        assert np.linalg.norm(rho-rho.conj().T)<1e-10
        assert abs(np.trace(rho)-1)<1e-10
        assert np.linalg.eigvalsh(rho)[0]>-1e-10
        cache[key]=metrics(rho)
    return cache[key]
for scan,points in [('cx_noise',[(0.,p) for p in [0.,.001,.005,.01,.02]]),
                    ('single_noise',[(p,.005) for p in [0.,.0001,.0005,.001,.002]])]:
 for budget in [6,12,18]:
  for kind in ['standard','conserving']:
   for seed in SEEDS:
    for p1,p2 in points:
     m=measure(budget,kind,seed,p1,p2)
     if p1==p2==0:
      expected=next(r for r in ideal if r['budget']==budget and r['design']==kind and r['seed']==seed)
      np.testing.assert_allclose(m['error_J'],expected['error_J'],atol=1e-9)
     noise.append(dict(scan=scan,budget=budget,design=kind,seed=seed,p1=p1,p2=p2,**m))
 print('finished',scan,flush=True)
write('noise_scan.csv',noise)

# At one representative budget, change only ideal -> noisy objective.
noisy_trials=[];noisy_traces=[]
sim=backend(.0005,.005)
for kind in ['standard','conserving']:
 q=circuit(kind,12)
 for seed in SEEDS:
  initial=np.random.default_rng(seed).normal(0,.5,q.num_parameters)
  best=np.inf;best_x=initial.copy();n=0;callbacks=0
  def objective(x):
   global best,best_x,n
   c=compile_circuit(q,x)
   assert c.count_ops()['cx']==12
   m=metrics(density(c,sim));n+=1
   if m['error_J']<best: best,best_x=m['error_J'],x.copy()
   noisy_traces.append(dict(budget=12,design=kind,seed=seed,evaluation=n,best_error_J=best,current_error_J=m['error_J']))
   return m['error_J']
  def callback(x):
   global callbacks
   callbacks+=1
  result=minimize(objective,initial,method='COBYLA',callback=callback,options={'maxiter':150,'tol':1e-6,'rhobeg':.5})
  assert result.nfev==n<=150
  c=compile_circuit(q,best_x);m=metrics(density(c,sim))
  frozen=measure(12,kind,seed,.0005,.005)
  noisy_trials.append(dict(budget=12,design=kind,seed=seed,evaluations=n,callback_iterations=callbacks,
                           success=bool(result.success),p1=.0005,p2=.005,frozen_error_J=frozen['error_J'],
                           u_count=c.count_ops()['u'],compiled_depth=c.depth(),**m,best_angles=json.dumps(best_x.tolist())))
  print('noisy optimization',kind,seed,n,m['error_J'],flush=True)
  write('noisy_training_trials.csv',noisy_trials);write('noisy_training_traces.csv',noisy_traces)

summary=[]
for budget in [6,12,18]:
 for kind in ['standard','conserving']:
  group=[r for r in ideal if r['budget']==budget and r['design']==kind]
  z=[r for r in noise if r['scan']=='single_noise' and r['budget']==budget and r['design']==kind and r['p1']==.0005]
  summary.append(dict(budget=budget,design=kind,parameters=group[0]['parameters'],
                      ideal_error_median_J=float(np.median([r['error_J'] for r in group])),
                      relative_error_median=float(np.median([r['relative_error'] for r in group])),
                      fidelity_median=float(np.median([r['ground_fidelity'] for r in group])),
                      sector_weight_median=float(np.median([r['sector_weight'] for r in group])),
                      u_count=group[0]['u_count'],compiled_depth=group[0]['compiled_depth'],
                      noisy_error_median_J=float(np.median([r['error_J'] for r in z])),
                      noisy_sector_weight_median=float(np.median([r['sector_weight'] for r in z]))))
write('summary.csv',summary)
settings=dict(qubits=6,edges=EDGES,delta=1.5,pauli_convention=True,initial_ones=[1,3,5],E0=E0,
               seeds=SEEDS,cap=150,optimizer='COBYLA',rhobeg=.5,tol=1e-6,initial_distribution='Normal(0,0.5 rad)',
               basis=['u','cx'],optimization_level=3,seed_transpiler=520,
               frozen_noise_scans=['p2 varies, p1=0','p1 varies, p2=0.005'],noisy_training_budget=12,
               noisy_training_p1=.0005,noisy_training_p2=.005,
               noise_channel='D_lambda(rho)=(1-lambda)rho+lambda I/d on each gate support',
               noise_note='Gate-local depolarization only; no idle, readout, shot or device-timing model',
               scan_note='Frozen parameters for scans; noisy optimization is a separate six-run experiment',
               versions=dict(qiskit=qiskit.__version__,aer=qiskit_aer.__version__,numpy=np.__version__,scipy=scipy.__version__))
(RESULTS/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
print('FINAL SUMMARY',json.dumps(summary,indent=2),flush=True)
