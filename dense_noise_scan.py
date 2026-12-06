"""Add five CNOT-noise levels using saved ideal angles; reuse all existing samples."""
import csv,json
import numpy as np
from model import ROOT,SEEDS,E0,circuit,compile_circuit,backend,density,metrics

OUT=ROOT/'results'/'noise_scan_dense.csv'
with (ROOT/'results'/'noise_scan.csv').open(newline='') as f:old=list(csv.DictReader(f))
with (ROOT/'results'/'ideal_trials.csv').open(newline='') as f:trials=list(csv.DictReader(f))
levels=sorted(set([0,.001,.005,.01,.02]+[i*.0025 for i in range(9)]))
def key(b,k,s,p):return (int(b),k,int(s),round(float(p),10))
cache={key(r['budget'],r['design'],r['seed'],r['p2']):r for r in old if r['scan']=='cx_noise' and int(r['budget']) in [12,18]}
if OUT.exists():
    with OUT.open(newline='') as f:
        for r in csv.DictReader(f):cache[key(r['budget'],r['design'],r['seed'],r['p2'])]=r
rows=[];new_calls=0;reused=0
for b in [12,18]:
    for kind in ['standard','conserving']:
        for seed in SEEDS:
            trial=next(r for r in trials if int(r['budget'])==b and r['design']==kind and int(r['seed'])==seed)
            compiled=compile_circuit(circuit(kind,b),np.array(json.loads(trial['best_angles'])))
            for p2 in levels:
                ident=key(b,kind,seed,p2)
                if ident in cache:
                    row=cache[ident];reused+=1
                else:
                    rho=density(compiled,backend(0.,p2))
                    assert abs(np.trace(rho)-1)<1e-10
                    assert np.linalg.eigvalsh(rho)[0]>-1e-10
                    row=dict(scan='cx_noise',budget=b,design=kind,seed=seed,p1=0.,p2=p2,**metrics(rho))
                    cache[ident]=row;new_calls+=1
                assert abs(float(row['relative_error'])-float(row['error_J'])/abs(E0))<1e-12
                rows.append(row)
            print('finished',b,kind,seed,flush=True)
with OUT.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
assert len(rows)==120 and len(levels)==10
metadata=dict(noise_levels=levels,samples_per_curve=len(levels),seeds=SEEDS,budgets=[12,18],
              frozen_ideal_angles=True,single_qubit_noise=0.,new_density_evaluations_this_run=new_calls,
              reused_samples=reused,total_rows=len(rows),relative_error_denominator=abs(E0))
(ROOT/'results'/'dense_noise_settings.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata))
