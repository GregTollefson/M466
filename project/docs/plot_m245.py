"""Regenerate M2.4.5 plots from the archived aggregate CSV."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
FIG=ROOT/'figures'; FIG.mkdir(exist_ok=True)
d=pd.read_csv(ROOT/'data'/'m245_vcycle_gpu_t16.csv')
methods=['CPU Baseline','CPU Workspace','CPU Combined','GPU Resident','GPU Transfer']
assert len(d)==50 and not d.duplicated(['N','method']).any()
p=d.pivot(index='N',columns='method',values='median_ms').sort_index()
assert set(p.columns)==set(methods) and not p.isna().any().any()
assert (d.max_abs_error==0).all()
best=p[methods[:3]].min(axis=1)
for label, vals in [('speedup_baseline',p['CPU Baseline']),('speedup_best_cpu',best)]:
    assert np.allclose(d[label],d.N.map(vals)/d.median_ms,rtol=1e-10)

def plot(name,title,ylabel,series,logy=True,parity=False):
    fig,ax=plt.subplots(figsize=(8,4.6))
    for label,values in series:
        ax.plot(values.index,values,'-o',markersize=4,label=label)
    if parity: ax.axhline(1,color='gray',linestyle='--',label='Break-even')
    ax.set(xscale='log',yscale='log' if logy else 'linear',xlabel='Fine-grid interior dimension N',ylabel=ylabel,title=title)
    ax.grid(True,which='both',alpha=.2)
    ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(FIG/name,dpi=180,bbox_inches='tight');plt.close(fig)

plot('m245_vcycle_latency.png','Complete V-cycle runtime','Median runtime (ms)',[(m,p[m]) for m in methods])
plot('m245_speedup_baseline.png','Speedup relative to original CPU V-cycle','CPU baseline median / method median',[(m,p['CPU Baseline']/p[m]) for m in methods[1:]],parity=True)
plot('m245_speedup_best_cpu.png','GPU speedup relative to fastest CPU method','Best CPU median / GPU median',[(m,best/p[m]) for m in methods[3:]],parity=True)
plot('m245_transfer_latency.png','Effect of host-device transfers','Median runtime (ms)',[(m,p[m]) for m in methods[3:]])
r=d.pivot(index='N',columns='method',values='relative_residual').sort_index()
assert np.allclose(r.to_numpy(),r.iloc[:,0].to_numpy()[:,None],rtol=1e-12)
plot('m245_relative_residual.png','Relative residual after one V-cycle','Relative residual', [('All five implementations (overlapping)',r.iloc[:,0])],logy=False)
print('Validated 50 aggregate observations; generated five plots.')
