"""Plot the median relative errors of the final fixed-noise depth experiment."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
with (ROOT/'results/fixed_noise_depth/summary.csv').open(newline='') as f:rows=list(csv.DictReader(f))
plt.rcParams.update({'font.family':'Times New Roman','font.size':12,'text.color':'black',
                     'axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
labels={'standard':'Ry + CNOT','conserving':'Magnetization-conserving'}
fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
for ax,column,title in zip(axes,['ideal_relative_error_percent','noisy_relative_error_percent'],
                           ['Ideal-trained parameters','Fixed gate noise; ideal angles frozen']):
    for kind in labels:
        group=[r for r in rows if r['design']==kind]
        ax.plot([int(r['budget']) for r in group],[float(r[column]) for r in group],
                marker='o',label=labels[kind])
    ax.set_xticks([12,18,24,30,36,48]);ax.set_xlabel('CNOT count per circuit')
    ax.set_title(title,fontsize=12);ax.set_ylim(bottom=0)
axes[0].set_ylabel('Median relative energy error (%)')
axes[0].set_ylim(0,1.1*max(float(r['noisy_relative_error_percent']) for r in rows))
axes[0].legend(frameon=False,fontsize=10)
fig.text(.5,.01,'3 seeds; at most 150 ideal energy evaluations per run; '
         r'$\lambda_{CX}=0.005$, $\lambda_{1q}=0.0005$',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.055,1,1])
(ROOT/'figures').mkdir(exist_ok=True)
for ext in ['png','pdf']:fig.savefig(ROOT/'figures'/f'fixed_noise_depth.{ext}',dpi=220,bbox_inches='tight')
print(ROOT/'figures/fixed_noise_depth.png')
