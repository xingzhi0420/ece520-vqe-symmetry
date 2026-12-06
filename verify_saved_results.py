from pathlib import Path
import io
import csv,json
import numpy as np

ROOT=Path(__file__).resolve().parent;WORK=ROOT/'results';FIG=WORK
meta=json.loads((ROOT/'results/paper_numbers.json').read_text());settings=json.loads((ROOT/'results/settings.json').read_text())
def rows(name):return list(csv.DictReader(io.StringIO((ROOT/name).read_text())))
trials=rows('results/ideal_trials.csv');trace=rows('results/ideal_traces.csv')
noise=rows('results/noise_scan.csv');dense=rows('results/noise_scan_dense.csv');reopt=rows('results/noisy_training_trials.csv')

# Independent bit-basis construction, rather than reusing the archived Qiskit matrix.
H=np.zeros((64,64));edges=[(0,1),(1,2),(3,4),(4,5),(0,3),(1,4),(2,5)]
for b in range(64):
    for i,j in edges:
        ai=(b>>i)&1;aj=(b>>j)&1
        H[b,b]+=1.5*(1-2*ai)*(1-2*aj)
        if ai!=aj:H[b^((1<<i)|(1<<j)),b]+=2
values,vectors=np.linalg.eigh(H);E0=float(values[0]);assert abs(E0-meta['E0'])<1e-11
counts=np.array([b.bit_count() for b in range(64)])
assert np.linalg.norm(H@np.diag(counts)-np.diag(counts)@H)<1e-12
assert np.sum(abs(vectors[counts!=3,0])**2)<1e-12
sector_min={str(n):float(np.linalg.eigvalsh(H[np.ix_(counts==n,counts==n)])[0]) for n in range(7)}
for n,value in sector_min.items():assert abs(value-meta['sector_energies'][n])<1e-10

def ry(state,q,angle):
    c=np.cos(angle/2);s=np.sin(angle/2);out=state.copy()
    for b in range(64):
        if not(b>>q)&1:
            d=b^(1<<q);out[b]=c*state[b]-s*state[d];out[d]=s*state[b]+c*state[d]
    return out
def cx(state,a,b):
    out=state.copy()
    for x in range(64):
        if (x>>a)&1 and not((x>>b)&1):
            y=x^(1<<b);out[x]=state[y];out[y]=state[x]
    return out
def exchange(state,a,b,angle):
    out=state.copy();c=np.cos(angle/2);s=np.sin(angle/2)
    for x in range(64):
        if ((x>>a)&1)==1 and ((x>>b)&1)==0:
            y=x^(1<<a)^(1<<b);out[x]=c*state[x]-s*state[y];out[y]=s*state[x]+c*state[y]
    return out
pairsets=[[(0,1),(2,5),(3,4)],[(0,3),(1,2),(4,5)]]
differences=[]
for r in trials:
    budget=int(r['budget']);L=budget//6;angles=json.loads(r['best_angles']);v=np.zeros(64);v[42]=1
    if r['design']=='standard':
        j=0
        for stage in range(2*L):
            for q in ([0,2,3] if stage==0 else range(6)):v=ry(v,q,angles[j]);j+=1
            for a,b in pairsets[stage%2]:v=cx(v,a,b)
    else:
        pairs=[p for k in range(L) for p in pairsets[k%2]]
        order=list(range(3)) if L==1 else [0,4,1,5,2,3]+list(range(6,len(pairs)))
        for j in order:v=exchange(v,*pairs[j],angles[j])
        assert np.sum(abs(v[counts!=3])**2)<1e-12
    assert abs(np.linalg.norm(v)-1)<1e-12
    difference=abs(float(v@H@v)-float(r['energy_J']));differences.append(difference);assert difference<1e-9,(r,difference)

first_passage={}
for budget in [6,12,18]:
    for kind in ['standard','conserving']:
        selected=[r for r in trials if int(r['budget'])==budget and r['design']==kind]
        expected=next(r for r in meta['summary'] if int(r['budget'])==budget and r['design']==kind)
        med=float(np.median([float(r['error_J']) for r in selected]));assert abs(med-float(expected['ideal_error_median_J']))<1e-10
        hits=[]
        for seed in [520,521,522]:
            t=[r for r in trace if int(r['budget'])==budget and r['design']==kind and int(r['seed'])==seed]
            y=[float(r['best_error_J']) for r in t];assert np.all(np.diff(y)<=1e-9)
            hits.append(min(int(r['evaluation']) for r in t if float(r['best_error_J'])<=3))
        first_passage[f'{budget}_{kind}']=float(np.median(hits))
        if budget in [12,18]:
            expected_cost=next(r for r in meta['resources'] if r['budget']==budget and r['design']==kind)
            assert first_passage[f'{budget}_{kind}']==expected_cost['evaluations']
            assert expected_cost['cumulative_cnot']==budget*expected_cost['evaluations']
        frozen=[r for r in noise if r['scan']=='single_noise' and int(r['budget'])==budget and r['design']==kind and float(r['p1'])==.0005 and float(r['p2'])==.005]
        assert abs(float(np.median([float(r['error_J']) for r in frozen]))-float(expected['noisy_error_median_J']))<1e-10
for kind in ['standard','conserving']:
    assert abs(float(np.median([float(r['error_J']) for r in reopt if r['design']==kind]))-meta['noisy_training_medians'][kind])<1e-10
validation={'ground_energy':E0,'sector_minima':sector_min,'ideal_trials_independently_replayed':18,
    'maximum_energy_difference':max(differences),'first_passage_medians':first_passage,
    'fixed_noise_medians_verified':True,'noisy_reoptimization_medians_verified':True}
(WORK/'independent_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf-8')

print(json.dumps(validation, indent=2))
