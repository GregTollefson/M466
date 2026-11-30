#!/usr/bin/env python3
"""Generate static M2.3 report figures. Run from M466/project."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOCS = Path('docs')
FIG = DOCS / 'figures'
THREADS = (1, 2, 4, 8, 16, 32)
GRIDS = (63, 127, 255, 511, 1023, 2047)
METHODS = ('Baseline', 'Adaptive', 'Workspace', 'Combined')


def read(name):
    with (DOCS / 'data' / name).open(newline='') as f:
        return {(int(r['threads']), int(r['N']), r['method']): r for r in csv.DictReader(f)}


def finish(fig, ax, filename):
    ax.grid(True, alpha=.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=180, bbox_inches='tight')
    plt.close(fig)


def threads_plot(data, key, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for m in METHODS:
        ax.plot(range(len(THREADS)), [float(data[t,2047,m][key]) for t in THREADS], marker='o', label=m)
    ax.set(xticks=range(len(THREADS)), xticklabels=THREADS, xlabel='Julia threads', ylabel=ylabel, title=title, ylim=(0,None))
    finish(fig, ax, filename)


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    v = read('m23_workspace.csv')
    s = read('m23_solver.csv')
    threads_plot(v,'median_ms','Median V-cycle time (ms)','M2.3 V-cycle runtime, N = 2047','m23_vcycle.png')
    threads_plot(s,'median_s','Median complete solve time (s)','M2.3 complete solve, N = 2047','m23_solver.png')
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for m in ('Baseline','Workspace'):
        ax.plot(range(len(GRIDS)),[float(v[1,n,m]['allocated_bytes'])/1e6 for n in GRIDS],marker='o',label=m)
    ax.set(xticks=range(len(GRIDS)),xticklabels=GRIDS,xlabel='Grid dimension N',ylabel='Cumulative allocation (MB)',title='M2.3 allocation per V-cycle, one thread',ylim=(0,None))
    finish(fig,ax,'m23_allocations.png')
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for t in THREADS:
        ax.plot(range(len(GRIDS)),[float(v[t,n,'Combined']['speedup']) for n in GRIDS],marker='o',label=f'{t} threads')
    ax.axhline(1,linestyle='--',linewidth=1,label='Break-even')
    ax.set(xticks=range(len(GRIDS)),xticklabels=GRIDS,xlabel='Grid dimension N',ylabel='Within-process speedup',title='M2.3 combined V-cycle speedup',ylim=(0,None))
    finish(fig,ax,'m23_grid_speedup.png')
    print('Generated M2.3 figures in docs/figures/')


if __name__ == '__main__':
    main()
