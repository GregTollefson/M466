# M2.4.6: Complete multigrid solver benchmark figures
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

DOCS = Path(__file__).resolve().parent
DATA = DOCS / 'data' / 'm246_solver_gpu_t16.csv'
FIGURES = DOCS / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
with DATA.open(newline='') as f:
    rows = list(csv.DictReader(f))
methods = ('CPU Baseline', 'CPU Workspace', 'CPU Combined', 'GPU Resident', 'GPU Transfer')
N = sorted({int(r['N']) for r in rows})
lookup = {(r['method'], int(r['N'])): r for r in rows}
assert len(rows) == len(lookup) == len(methods) * len(N)
markers = ('o-', 's-', '^-', 'D-', 'v-')
plt.rcParams.update({'figure.figsize': (8.5, 5.0), 'font.size': 11,
                     'axes.grid': True, 'grid.alpha': 0.25})

def values(method, key):
    return [float(lookup[method, n][key]) for n in N]

def finish(ax, filename):
    ax.set_xlabel('Interior grid dimension N')
    ax.xaxis.set_major_locator(FixedLocator(N))
    ax.xaxis.set_major_formatter(FixedFormatter([str(n) for n in N]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.legend()
    ax.figure.tight_layout()
    ax.figure.savefig(FIGURES / filename, dpi=300)
    plt.close(ax.figure)
    print(f'Created: {filename}')

fig, ax = plt.subplots()
for method, marker in zip(methods, markers):
    ax.loglog(N, values(method, 'median_ms'), marker, label=method)
ax.set_ylabel('Median time to convergence (ms)')
ax.set_title('Complete multigrid solver: execution time')
finish(ax, 'm246_execution_time.png')

fig, ax = plt.subplots()
for method, marker in zip(methods[1:], markers[1:]):
    ax.loglog(N, values(method, 'speedup_baseline'), marker, label=method)
ax.axhline(1, linestyle='--', label='Baseline parity (1×)')
ax.set_ylabel('Speedup relative to CPU baseline')
ax.set_title('Complete multigrid solver: cumulative speedup')
finish(ax, 'm246_speedup_baseline.png')

fig, ax = plt.subplots()
for method, marker in zip(methods[3:], markers[3:]):
    speedup = values(method, 'speedup_best_cpu')
    ax.loglog(N, speedup, marker, label=method)
    ax.annotate(f'{speedup[-1]:.2f}×', (N[-1], speedup[-1]),
                xytext=(-52, 9 if method == 'GPU Resident' else -15), textcoords='offset points')
ax.axhline(1, linestyle='--', label='Fastest CPU parity (1×)')
ax.set_ylabel('Speedup relative to fastest tested CPU method')
ax.set_title('Complete multigrid solver: GPU crossover')
ax.set_ylim(top=35)
finish(ax, 'm246_speedup_best_cpu.png')

fig, ax = plt.subplots()
ax.semilogx(N, values('CPU Baseline', 'cycles_max'), 'o-', label='All five methods (identical)')
ax.set_ylabel('V-cycles to convergence')
ax.set_yticks(range(4, 9))
ax.set_ylim(4, 8)
ax.set_title('Complete multigrid solver: convergence cycles')
finish(ax, 'm246_convergence_cycles.png')

fig, ax = plt.subplots()
ax.loglog(N, values('CPU Workspace', 'setup_median_ms'), 's-', label='CPU workspace')
ax.loglog(N, values('GPU Resident', 'setup_median_ms'), 'D-', label='GPU setup')
ax.set_ylabel('Median setup time (ms)')
ax.set_title('Complete multigrid solver: separately measured setup')
finish(ax, 'm246_setup_time.png')
