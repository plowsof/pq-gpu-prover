# block-charts.py OUTDIR: draws docs/block-time.png and docs/block-memory.png from the 3090 runs
# (bench/block-scaling-3090.txt). Run: python3 bench/block-charts.py docs
import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = sys.argv[1]
CPU, GPU, REF, INK, MUTED = "#0072B2", "#E69F00", "#8a8a8a", "#222222", "#666666"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
n = [2, 8, 16, 24, 42, 80, 160]
cpu_t = [1.97, 9.29, 22.96, 52.47, 95.71, 235.8, 478.6]
gpu_t = [2.49, 7.95, 15.63, 31.89, 48.23, 126.6, 251.6]

def base(title, ylabel):
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("transfers in the block"); ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12)
    ax.set_xlim(0, 172); ax.set_xticks([0, 20, 40, 60, 80, 100, 120, 140, 160])
    return fig, ax

def foot(fig, text):
    fig.text(0.01, 0.01, text, fontsize=8.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.07 if "\n" in text else 0.04, 1, 1))

# proving time
fig, ax = base("Proving time by block size, CPU against GPU hybrid", "seconds")
ax.set_ylim(0, 520)
ax.axhline(120, color=REF, lw=1, ls=(0, (5, 4)))
ax.text(3, 126, "120 s: one Monero block", color=MUTED, fontsize=9.5)
ax.axvline(42, color=REF, lw=1, ls=(0, (2, 4)))
ax.text(44, 500, "42: largest single proof;\nabove it, leaves of 40 + a fold", color=MUTED, fontsize=9.5, va="top")
ax.plot(n, cpu_t, color=CPU, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="CPU only")
ax.plot(n, gpu_t, color=GPU, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="GPU hybrid (card + CPU)")
for xs, ys, c in ((n, cpu_t, CPU), (n, gpu_t, GPU)):
    for x, y in zip(xs, ys):
        if x in (42, 80, 160):
            ax.annotate(f"{y:.0f} s" if y >= 100 else f"{y:.1f} s", (x, y), textcoords="offset points",
                        xytext=(-8, 8), ha="right", fontsize=9, color=INK)
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), frameon=False)
foot(fig, "Measured 22 Dec 2026: RTX 3090 (24 GB) + AMD EPYC 7443, 23 cores, huge pages on. Proving only; every proof verified.")
fig.savefig(f"{out}/block-time.png"); plt.close(fig)

# peak memory
cpu_m = [10, 40, 79, 146, 242, 238, 238]
gn, gpu_m = [16, 24, 80, 160], [88, 171, 289, 294]
fig, ax = base("Peak memory by block size", "GiB")
ax.set_ylim(0, 330)
for g in (64, 128, 256):
    ax.axhline(g, color=REF, lw=1, ls=(0, (5, 4)))
    ax.text(140, g + 4, f"{g} GB of RAM", color=MUTED, fontsize=9.5, ha="center")
ax.plot(n, cpu_m, color=CPU, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="CPU only")
ax.plot(gn, gpu_m, color=GPU, lw=2, marker="o", ms=6, mec="white", mew=1.5, label="GPU hybrid, host memory (read at 16, 24, 80, 160)")
for x, y in zip(n, cpu_m):
    ax.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(7, -14), ha="left", fontsize=9, color=INK)
for x, y in zip(gn, gpu_m):
    ax.annotate(f"{y}", (x, y), textcoords="offset points", xytext=(-6, 7), ha="right", fontsize=9, color=INK)
ax.legend(loc="lower right", frameon=False)
foot(fig, "Measured on the same box. Above 42 transfers the leaves are proved one after another, so memory stays at one leaf's worth.\nThe card's own 24 GB is not counted.")
fig.savefig(f"{out}/block-memory.png"); plt.close(fig)
