"""Optional full reproduction of the 18 ideal VQE trials. Not needed to build documents."""
import csv,json,numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector
from model import *
with (ROOT/'results'/'ideal_trials.csv').open(newline='') as f: reference=list(csv.DictReader(f))
for budget in [6,12,18]:
 for kind in ['standard','conserving']:
  q=circuit(kind,budget)
  for seed in SEEDS:
   best=np.inf;n=0
   def objective(x):
    global best,n
    state=Statevector.from_instruction(q.assign_parameters(x)).data
    error=float(np.vdot(state,H@state).real)-E0;n+=1;best=min(best,error)
    return error
   x=np.random.default_rng(seed).normal(0,.5,q.num_parameters)
   result=minimize(objective,x,method='COBYLA',options={'maxiter':150,'tol':1e-6,'rhobeg':.5})
   row=next(r for r in reference if int(r['budget'])==budget and r['design']==kind and int(r['seed'])==seed)
   np.testing.assert_allclose(best,float(row['error_J']),atol=1e-7)
   assert n==int(row['evaluations'])
   print(budget,kind,seed,n,best,flush=True)
