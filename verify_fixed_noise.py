"""Independent NumPy-only replay of all 36 saved final ideal states."""
from pathlib import Path
import csv,json
import numpy as np
ROOT=Path(__file__).resolve().parent
settings=json.loads((ROOT/'results/fixed_noise_depth/settings.json').read_text())
with (ROOT/'results/fixed_noise_depth/ideal_trials.csv').open(newline='') as f:trials=list(csv.DictReader(f))
# Independent bit-basis construction, rather than reusing the archived Qiskit matrix.
H=np.zeros((64,64));edges=[(0,1),(1,2),(3,4),(4,5),(0,3),(1,4),(2,5)]
for b in range(64):
    for i,j in edges:
        ai=(b>>i)&1;aj=(b>>j)&1
        H[b,b]+=1.5*(1-2*ai)*(1-2*aj)
        if ai!=aj:H[b^((1<<i)|(1<<j)),b]+=2
values,vectors=np.linalg.eigh(H);E0=float(values[0]);assert abs(E0-settings['exact_ground_energy_J'])<1e-11
counts=np.array([b.bit_count() for b in range(64)])
assert np.linalg.norm(H@np.diag(counts)-np.diag(counts)@H)<1e-12
assert np.sum(abs(vectors[counts!=3,0])**2)<1e-12
sector_min={str(n):float(np.linalg.eigvalsh(H[np.ix_(counts==n,counts==n)])[0]) for n in range(7)}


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


assert len(differences)==36
result=dict(independently_replayed_ideal_states=36,maximum_energy_difference_J=max(differences),
            exact_ground_energy_J=E0,all_energies_match=True)
(ROOT/'results/fixed_noise_depth/independent_validation.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
