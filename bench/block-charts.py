# block-charts.py OUTDIR: draws docs/block-tree.png, block-time.png, block-memory.png and block-timeline.png.
# CPU: bench/block-scaling-3090.txt. GPU: bench/block-rebuild-3090.txt, read from the log itself.
# Run: python3 bench/block-charts.py docs
import os, re, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
CPU, GPU, FOLD, REF, INK, MUTED = "#0072B2", "#E69F00", "#009E73", "#8a8a8a", "#222222", "#666666"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def read(path, on_cpu=False, lanes48=False):
    """{transfers: (leaf seconds, fold seconds, peak GiB)} of the runs in a log, each opened by its === line: the
    GPU's or the CPU's, with 28 arithmetic operations a row or 48."""
    runs = {}
    for part in open(path).read().split("\n=== ")[1:]:
        head = part.split("\n")[0]
        if ("Plonky3 on the CPU" in head) != on_cpu or ("48 lanes" in head or "ALU_LANES=48" in head) != lanes48:
            continue
        gib = re.search(r"Maximum resident set size \(kbytes\): (\d+)", part)
        gib = int(gib.group(1)) / 2**20 if gib else None
        one = re.search(r"outer proof \(blake2s, (\d+) transfers\).*?proved in ([\d.]+)s", part)
        each = re.search(r"^block 0: (\d+) transfers", part, re.M)
        leaves = [float(x) for x in re.findall(r"^block \d+: \d+ transfers.*?proved in ([\d.]+)s", part, re.M)]
        fold = re.search(r"^day proof .*?proved in ([\d.]+)s", part, re.M)
        if one:
            runs[int(one.group(1))] = ([float(one.group(2))], 0.0, gib)
        elif leaves and fold:
            runs[int(each.group(1)) * len(leaves)] = (leaves, float(fold.group(1)), gib)
    return runs


# the CPU runs of 2, 8 and 42 transfers are in the first part of their log, without === lines
cpu = {2: ([1.97], 0.0, 10.0), 8: ([9.29], 0.0, 39.6), 16: ([22.96], 0.0, 78.8), 24: ([52.47], 0.0, 145.7),
       42: ([95.71], 0.0, 241.6), 80: ([95.54, 95.78], 44.48, 238.2),
       160: ([94.82, 96.31, 95.70, 96.16], 95.60, 238.4)}
log = os.path.join(here, "block-rebuild-3090.txt")
gpu = read(log)
gpu.pop(71)  # 71 at 28 a row is slower and needs more memory than at 48, which is drawn on its own
# leaves of 71 transfers, 48 arithmetic operations a row
gpu71, cpu71 = read(log, lanes48=True), read(log, on_cpu=True, lanes48=True)
BOX = "RTX 3090 (24 GB) at 225 W + AMD EPYC 7443, 23 threads, huge pages on"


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


def lines(ax, k, fmt, marks, above=()):
    for runs, c, label, dx, dy, ha in ((cpu, CPU, "CPU only", -8, 8, "right"), (gpu, GPU, "GPU", 8, -14, "left")):
        xs = [n for n in sorted(runs) if k(runs[n]) is not None]
        ys = [k(runs[n]) for n in xs]
        ax.plot(xs, ys, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=label)
        for x, y in zip(xs, ys):
            if x in marks:
                # the CPU's 42 sits just under a dashed line: its label goes beside it
                at = (9, -13, "left") if (x, c) == (42, CPU) else (dx, dy, ha)
                if c == GPU and x in above:
                    at = (0, 8, "center")
                ax.annotate(fmt(y), (x, y), textcoords="offset points", xytext=at[:2], ha=at[2], fontsize=9, color=INK)


def leaves71(ax, k, fmt, places):
    """The runs with leaves of 71 transfers, as diamonds of their own."""
    for runs, c, label in ((cpu71, CPU, "CPU, leaves of 71"), (gpu71, GPU, "GPU, leaves of 71")):
        xs = [n for n in sorted(runs) if k(runs[n]) is not None]
        if xs:
            ax.plot(xs, [k(runs[n]) for n in xs], color=c, lw=0, marker="D", ms=8, mec=INK, mew=1.2, label=label, zorder=5)
        for n in xs:
            dx, dy, ha = places[(c, n)]
            ax.annotate(fmt(k(runs[n])), (n, k(runs[n])), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=9,
                        color=INK, fontweight="bold")


# proving time
fig, ax = base("Proving time by block size", "seconds")
ax.set_ylim(0, 520)
ax.axhline(120, color=REF, lw=1, ls=(0, (5, 4)))
ax.text(3, 126, "120 s: one Monero block", color=MUTED, fontsize=9.5)
ax.axvline(42, color=REF, lw=1, ls=(0, (2, 4)))
ax.text(44, 500, "lines: one proof up to 42,\nthen leaves of 40 + a fold", color=MUTED, fontsize=9.5, va="top")
secs = lambda y: f"{y:.0f} s" if y >= 100 else f"{y:.1f} s"
lines(ax, lambda r: sum(r[0]) + r[1], secs, (42, 80, 160))
leaves71(ax, lambda r: sum(r[0]) + r[1], secs, {(GPU, 71): (0, -17, "center"), (GPU, 142): (0, -18, "center"), (CPU, 71): (10, -5, "left")})
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), frameon=False)
foot(fig, f"Measured: {BOX}. Proving only; every proof verified.")
fig.savefig(f"{out}/block-time.png"); plt.close(fig)

# peak memory
fig, ax = base("Peak RAM by block size", "GiB")
ax.set_ylim(0, 345)
for g in (64, 128, 256):
    ax.axhline(g, color=REF, lw=1, ls=(0, (5, 4)))
    ax.text(112, g - 12 if g == 64 else g + 4, f"{g} GB of RAM", color=MUTED, fontsize=9.5, ha="center")
lines(ax, lambda r: r[2], lambda y: f"{y:.0f}", (8, 16, 24, 42, 80, 160), above=(42, 80, 160))
leaves71(ax, lambda r: r[2], lambda y: f"{y:.0f}", {(GPU, 71): (0, 10, "center"), (GPU, 142): (0, 10, "center"), (CPU, 71): (10, -4, "left")})
ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=10)
foot(fig, "Measured on the same machine type. Lines: one proof up to 42 transfers, then leaves of 40 and a fold. Leaves are\n"
          "proved one after another, so RAM follows the size of a leaf, not of the block. The card's 24 GB is not counted.")
fig.savefig(f"{out}/block-memory.png"); plt.close(fig)

# one machine against four, 160 transfers
fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
rows = [("CPU, one machine\nmeasured", cpu[160], CPU, False), ("GPU, one machine\nmeasured", gpu[160], GPU, False),
        ("CPU, 4 machines\nworked out, not run", cpu[160], CPU, True), ("GPU, 4 machines\nworked out, not run", gpu[160], GPU, True)]
y, ticks = 0.0, []
for label, (leaves, fold, _), c, wide in rows:
    top, at = y, 0.0
    for i, t in enumerate(leaves):
        ax.barh(y, t, left=0 if wide else at, height=0.8, color=c, edgecolor="white", lw=1.5)
        ax.text((0 if wide else at) + t / 2, y, f"L{i + 1}", color="white", ha="center", va="center", fontsize=9)
        at += t
        if wide and i < len(leaves) - 1:
            y += 0.9
    start, mid = (max(leaves), (top + y) / 2) if wide else (at, y)
    ax.barh(mid, fold, left=start, height=0.8, color=FOLD, edgecolor="white", lw=1.5)
    ax.text(start + fold / 2, mid, "fold", color="white", ha="center", va="center", fontsize=9)
    ax.text(start + fold + 5, mid, f"{start + fold:.0f} s", color=INK, va="center", fontsize=10, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ticks.append(((top + y) / 2, label))
    y += 1.5
ax.axvline(120, color=INK, lw=1.2, ls=(0, (3, 3)), zorder=0)
ax.text(122, -0.75, "120 s: one Monero block", color=MUTED, fontsize=9)
ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], color=INK, fontsize=10)
ax.set_ylim(y - 0.6, -1.1); ax.set_xlim(0, 530); ax.set_xticks([0, 60, 120, 180, 240, 300, 360, 420, 480])
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0); ax.set_xlabel("seconds")
ax.set_title("A block of 160 transfers: 4 leaves of 40, then a fold", loc="left", fontsize=13, color=INK, pad=12)
foot(fig, f"{BOX}. Proving only. The four-machine rows are worked out from the measured\nleaf and fold times: the leaves do not need each other, the fold follows the slowest.")
fig.savefig(f"{out}/block-timeline.png"); plt.close(fig)
# how a block gets proved, with the 160-transfer block's numbers
from matplotlib.patches import FancyBboxPatch
c, g = cpu[160], gpu[160]
fig, ax = plt.subplots(figsize=(10, 5.7), dpi=150)
ax.set_xlim(0, 100); ax.set_ylim(0, 57); ax.axis("off")


def box(x, y, w, h, color, lines, ink, edge=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=color, ec=edge, lw=1.3))
    step = h / (len(lines) + 0.6)
    for i, (text, size, weight) in enumerate(lines):
        ax.text(x + w / 2, y + h - step * (i + 0.8), text, color=ink, fontsize=size, fontweight=weight, ha="center", va="center")


def arrow(x0, y0, x1, y1, bend=0.0):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3,
                connectionstyle=f"arc3,rad={bend}", shrinkA=0, shrinkB=0))


ax.text(50, 55, "160 transfers, each with its own small proof from the wallet", ha="center", fontsize=12, color=INK, fontweight="bold")
for i in range(4):
    x = 1.5 + i * 24.6
    ax.scatter([x + 2.6 + 2.0 * (k % 10) for k in range(40)], [51.5 - 1.9 * (k // 10) for k in range(40)], s=26, marker="s", color="#a0a0a0")
    ax.text(x + 11.6, 42.9, "40 transfers", ha="center", fontsize=10, color=INK)
    arrow(x + 11.6, 41.8, x + 11.6, 38.6)
    box(x, 26, 23.2, 12.4, "#eef0f4", [(f"Leaf {i + 1}", 12.5, "bold"), ("checks 40 transfer proofs", 9.5, "normal"),
        (f"CPU {c[0][i]:.0f} s, {c[2]:.0f} GiB", 9.5, "normal"), (f"GPU {g[0][i]:.0f} s, {g[2]:.0f} GiB", 9.5, "normal")], INK)
    arrow(x + 11.6, 25.8, 41 + 6 * i, 19.8, 0.0)
box(35, 11.6, 30, 8, FOLD, [("Fold: checks the 4 leaves", 12, "bold"), (f"CPU {c[1]:.0f} s, GPU {g[1]:.0f} s", 10, "normal")], "white", FOLD)
arrow(50, 11.4, 50, 8.4)
box(35, 1.6, 30, 6.6, "white", [("One block proof, 5 MB", 12, "bold"), ("a node checks it in 30 to 45 ms", 9.5, "normal")], INK)
foot(fig, f"Measured: {BOX}. GiB: peak host memory. Leaves proved one after another.")
fig.savefig(f"{out}/block-tree.png"); plt.close(fig)
for name, runs in (("gpu", gpu), ("gpu71", gpu71), ("cpu71", cpu71)):
    print(name, {n: (round(sum(r[0]), 2), round(r[1], 2), r[2] and round(r[2], 1)) for n, r in sorted(runs.items())})
