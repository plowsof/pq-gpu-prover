# attempts-chart.py OUT.png: draws every kept-or-not attempt from bench/throughput.tsv and bench/table.tsv
# (rows with a GPU figure and equal roots), GPU and the same box's CPU as lines, on a log scale.
import csv, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
for p in ("bench/throughput.tsv", "bench/table.tsv"):
    try:
        rows += list(csv.DictReader(open(p), delimiter="\t"))
    except FileNotFoundError:
        pass
rows = sorted((r for r in rows if r["gpu_gcells_s"] and r["roots_equal"] == "yes"), key=lambda r: r["date_utc"])
xs = list(range(1, len(rows) + 1))
gpu = [float(r["gpu_gcells_s"]) for r in rows]
cpu = [float(r["cpu_gcells_s"]) for r in rows]

GPU, CPU, INK, MUTED = "#E69F00", "#0072B2", "#222222", "#666666"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
ax.set_yscale("log"); ax.set_ylim(0.1, 120)
ax.set_yticks([0.1, 0.3, 1, 3, 10, 30, 100]); ax.set_yticklabels(["0.1", "0.3", "1", "3", "10", "30", "100"])
ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
ax.plot(xs, gpu, lw=2, marker="o", ms=6, color=GPU, mec="white", mew=1.5, label="GPU", zorder=3)
ax.plot(xs, cpu, lw=2, marker="o", ms=6, color=CPU, mec="white", mew=1.5, label="CPU, same box", zorder=3)
ax.annotate(f"{gpu[-1]:.1f}", (xs[-1], gpu[-1]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, color=INK)
ax.annotate(f"{gpu[0]:.2f}", (xs[0], gpu[0]), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=9, color=INK)
# a new box: the GPU name changes between two attempts
for i in range(1, len(rows)):
    if rows[i]["gpu"] != rows[i - 1]["gpu"]:
        ax.axvline(i + 0.5, color="#8a8a8a", lw=1, ls=(0, (2, 4)))
        ax.text(i + 0.7, 100, rows[i]["gpu"].replace("NVIDIA GeForce ", "") + " box", color=MUTED, fontsize=9.5, va="top")
ax.text(0.7, 100, rows[0]["gpu"].replace("NVIDIA GeForce ", "") + " box", color=MUTED, fontsize=9.5, va="top")
ax.set_xticks(xs); ax.set_xlim(0.3, len(xs) + 0.7)
ax.set_xlabel("attempt"); ax.set_ylabel("billion extended cells per second (log scale)")
ax.set_title("BLAKE2s commit of one table, attempt by attempt", loc="left", fontsize=13, color=INK, pad=12)
ax.legend(loc="upper left", bbox_to_anchor=(0, 0.9), frameon=False)
fig.text(0.01, 0.01, "2^20 rows x 1968 columns, blowup 2. Every attempt's Merkle root equals the CPU's.",
         fontsize=8.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(sys.argv[1])
print(len(rows))
