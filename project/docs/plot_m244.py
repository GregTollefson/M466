"""Regenerate M2.4.4 figures from the archived CSVs (Matplotlib + pandas)."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)
a = pd.read_csv(DATA / 'm244_components_gpu.csv')
b = pd.read_csv(DATA / 'm244_launch_config_gpu.csv')
r = pd.read_csv(DATA / 'm244_launch_config_gpu_raw.csv')
components = ['Operator', 'Red-black', 'Residual', 'Restriction', 'Prolongation']
blocks = [(8,8),(16,8),(32,4),(16,16),(32,8),(64,4),(32,16)]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=180, bbox_inches='tight')
    plt.close(fig)

fig, ax = plt.subplots(figsize=(8,4.6))
for name, sub in a.groupby('component', sort=False):
    sub = sub.sort_values('N')
    ax.plot(sub.N, sub.cpu_median_ms, '--o', label=f'{name}: CPU', markersize=4)
    ax.plot(sub.N, sub.gpu_median_ms, '-s', label=f'{name}: GPU', markersize=4)
ax.set(xscale='log', yscale='log', xlabel='Fine-grid interior dimension N', ylabel='Median runtime (ms)', title='CPU and device-resident GPU component latency')
ax.grid(True, which='both', alpha=.2); ax.legend(ncol=2, fontsize=8)
save(fig, 'm244_component_latency.png')

fig, ax = plt.subplots(figsize=(8,4.6))
for name, sub in a.groupby('component', sort=False):
    sub = sub.sort_values('N')
    ax.plot(sub.N, sub.speedup, '-o', label=name, markersize=4)
ax.axhline(1, color='gray', linestyle='--', linewidth=1, label='Break-even')
ax.set(xscale='log', yscale='log', xlabel='Fine-grid interior dimension N', ylabel='CPU median / GPU median', title='Component speedup relative to serial in-place CPU')
ax.grid(True, which='both', alpha=.2); ax.legend()
save(fig, 'm244_component_speedup.png')

# Each cell compares the same component and N against the (32,8) median.
fig, axes = plt.subplots(5, 1, figsize=(9,11), sharex=True, constrained_layout=False)
ns = sorted(b.N.unique())
for ax, name in zip(axes, components):
    sub = b[b.component == name].set_index(['block_x','block_y','N'])
    vals = np.array([[sub.loc[(x,y,n), 'speedup_vs_baseline'] for n in ns] for x,y in blocks])
    im = ax.imshow(np.log2(vals), aspect='auto', cmap='RdBu', vmin=-1.3, vmax=1.3)
    ax.set_title(name, fontsize=10, loc='left')
    ax.set_yticks(range(len(blocks)), [f'{x}×{y}' for x,y in blocks], fontsize=7)
    ax.set_xticks(range(len(ns)), ns)
    for i in range(len(blocks)):
        for j in range(len(ns)):
            ax.text(j,i,f'{vals[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if abs(np.log2(vals[i,j]))>.75 else 'black')
axes[-1].set_xlabel('Fine-grid interior dimension N')
fig.suptitle('Launch configuration speedup relative to (32, 8)', fontsize=13)
fig.subplots_adjust(top=.95, bottom=.06, left=.12, right=.98, hspace=.48)
fig.savefig(FIG / 'm244_launch_heatmap.png', dpi=180, bbox_inches='tight'); plt.close(fig)

fig, axes = plt.subplots(1,3,figsize=(11,4.2))
for ax, (n,name,win) in zip(axes, [(511,'Restriction',(32,16)),(2047,'Operator',(16,8)),(2047,'Prolongation',(32,16))]):
    for block in [(32,8),win]:
        z=r[(r.N==n)&(r.component==name)&(r.block_x==block[0])&(r.block_y==block[1])].sort_values('repetition')
        ax.plot(z.repetition, z.time_ms*1000, '-o', markersize=3, label=str(block))
    ax.set(title=f'{name}, N={n}', xlabel='Repetition round', ylabel='Runtime (μs)', yscale='log')
    ax.grid(True, alpha=.25); ax.legend(fontsize=8)
fig.suptitle('Raw timing variability in selected launch comparisons')
save(fig, 'm244_launch_variability.png')
