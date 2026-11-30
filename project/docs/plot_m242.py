# M2.4.2: CUDA red-black Gauss-Seidel performance (static report data)
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

DOCS = Path(__file__).resolve().parent
DATA = DOCS / 'data' / 'm242_redblack_gpu_t16.csv'
FIGURES = DOCS / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
with DATA.open(newline='') as f:
    rows = list(csv.DictReader(f))
N = [int(row['N']) for row in rows]

def values(name):
    return [float(row[name]) for row in rows]

plt.rcParams.update({'figure.figsize': (8.5, 5.0), 'font.size': 11,
                     'axes.grid': True, 'grid.alpha': 0.25})

MODES = [('serial', 'o-', 'Serial CPU'), ('static', '^-', 'Static CPU (16 threads)'),
         ('adaptive', 'D-', 'Adaptive CPU (16 threads)'), ('gpu', 's-', 'GPU resident')]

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
for key, marker, label in MODES:
    ax.loglog(N, values(key + '_ms'), marker, label=label)
ax.set_ylabel('Median time per sweep (ms)')
ax.set_title('Red-black Gauss–Seidel: execution time')
finish(ax, 'm242_execution_time.png')

fig, ax = plt.subplots()
for key, marker, label in MODES[:3]:
    ax.loglog(N, values('gpu_' + key + '_speedup'), marker, label='GPU vs. ' + label)
ax.axhline(1, color='gray', linestyle='--', label='Equal runtime (1×)')
ax.set_ylabel('CPU median / GPU median')
ax.set_title('Red-black Gauss–Seidel: GPU speedup')
finish(ax, 'm242_speedup.png')

fig, ax = plt.subplots()
for key, marker, label in MODES:
    ax.loglog(N, values(key + '_MUPS'), marker, label=label)
ax.set_ylabel('Million interior updates per second (MUPS)')
ax.set_title('Red-black Gauss–Seidel: update throughput')
finish(ax, 'm242_throughput.png')
