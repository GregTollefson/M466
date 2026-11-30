# M2.4.1: CUDA Poisson operator performance (static report data)
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

DOCS = Path(__file__).resolve().parent
DATA = DOCS / "data" / "m241_operator_gpu.csv"
FIGURES = DOCS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
with DATA.open(newline="") as f:
    rows = list(csv.DictReader(f))

def values(name):
    return [float(row[name]) for row in rows]

N = [int(row["N"]) for row in rows]
plt.rcParams.update({"figure.figsize": (8.5, 5.0), "font.size": 11,
                     "axes.grid": True, "grid.alpha": 0.25})

def finish(ax, name):
    ax.set_xlabel("Interior grid dimension N")
    ax.xaxis.set_major_locator(FixedLocator(N))
    ax.xaxis.set_major_formatter(FixedFormatter([str(n) for n in N]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.legend()
    ax.figure.tight_layout()
    ax.figure.savefig(FIGURES / name, dpi=300)
    plt.close(ax.figure)
    print(f"Created: {name}")

fig, ax = plt.subplots()
for key, marker, label in [("cpu_ms", "o-", "CPU in-place (1 thread)"),
                           ("gpu_ms", "s-", "GPU resident"),
                           ("gpu_e2e_ms", "^-", "GPU including transfers")]:
    ax.loglog(N, values(key), marker, label=label)
ax.set_ylabel("Median execution time (ms)")
ax.set_title("Poisson operator: CPU vs. GPU execution time")
finish(ax, "m241_execution_time.png")

fig, ax = plt.subplots()
speedup = values("gpu_speedup")
ax.loglog(N, speedup, "s-", label="GPU resident")
ax.loglog(N, values("e2e_speedup"), "^-", label="GPU including transfers")
ax.axhline(1.0, linestyle="--", color="gray", label="CPU parity (1×)")
peak = max(range(len(N)), key=lambda i: speedup[i])
ax.annotate(f"{speedup[peak]:.2f}×", (N[peak], speedup[peak]),
            xytext=(-50, 9), textcoords="offset points")
ax.set_ylabel("Speedup relative to CPU")
ax.set_title("Poisson operator: GPU speedup")
ax.set_ylim(top=max(speedup)*1.7)
finish(ax, "m241_speedup.png")

fig, ax = plt.subplots()
ax.semilogx(N, values("cpu_bandwidth_GBs"), "o-", label="CPU in-place (1 thread)")
ax.semilogx(N, values("gpu_bandwidth_GBs"), "s-", label="GPU resident")
ax.set_ylabel("Effective logical bandwidth (GB/s)")
ax.set_title("Poisson operator: effective logical memory bandwidth")
finish(ax, "m241_bandwidth.png")
