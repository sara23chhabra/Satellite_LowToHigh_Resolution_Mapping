"""Figures for the paper, drawn from the numbers recorded in PROJECT_CONTEXT.md."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
names = {f.name for f in font_manager.fontManager.ttflist}
serif = [n for n in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if n in names] or ["serif"]
plt.rcParams.update({"font.family": serif[0], "font.size": 7.5, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
                     "ytick.major.size": 2, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID = "#222222", "#666666", "#dddddd"
W = 3.45

# ---------------- Fig: gain by region ----------------
groups = [
 ("Water", BLUE, [("Sundarbans", 2.28), ("Nagarjuna Sagar", 2.11), ("Vembanad", 1.13), ("Pulicat", 0.89), ("Chilika", 0.26)]),
 ("Farmland", ORANGE, [("Punjab", 2.13), ("Haryana", 1.84), ("Uttar Pradesh", 1.08), ("Godavari", 0.85), ("Mandya", 0.76)]),
 ("Desert", AQUA, [("Bikaner", 0.81), ("Jaisalmer", 0.78), ("Barmer", 0.61)]),
 ("Forest", YELLOW, [("Corbett", 0.90), ("Western Ghats", 0.58), ("Nagarhole", 0.53), ("Kanha", 0.47), ("Melghat", 0.43)]),
 ("Urban", MAGENTA, [("Ahmedabad", 0.76), ("Delhi", 0.54), ("Mumbai", 0.46), ("Hyderabad", 0.44), ("Jaipur", 0.41), ("Bengaluru", 0.37), ("Ludhiana", 0.36), ("Chennai", 0.28)]),
]
fig, ax = plt.subplots(figsize=(W, 4.6))
y, ticks, labels = 0.0, [], []
for gname, col, rows in groups:
    y0 = y
    for name, v in rows:
        ax.barh(y, v, height=0.62, color=col, edgecolor="none")
        ax.text(v + 0.03, y, "%+.2f" % v, va="center", ha="left", fontsize=6.5, color=INK)
        ticks.append(y); labels.append(name); y += 1
    mean = np.mean([v for _, v in rows])
    ax.text(2.72, (y0 + y - 1) / 2, "%s\nmean %+.2f" % (gname, mean), va="center", ha="left", fontsize=7, color=INK)
    y += 0.7
ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=6.8)
ax.invert_yaxis(); ax.set_xlim(0, 2.7); ax.set_ylim(y - 1.0, -0.8)
ax.set_xlabel("PSNR gain over bicubic (dB), 40 m → 10 m test set")
ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
fig.savefig("figs/gain_by_region_v2.png"); plt.close(fig)

# ---------------- Fig: what limits the model ----------------
fig, axs = plt.subplots(2, 2, figsize=(W, 3.5))
def bars(ax, xs, vals, title, ylim, col=BLUE, fmt="%+.3f"):
    x = np.arange(len(xs))
    ax.bar(x, vals, width=0.55, color=col)
    for i, v in enumerate(vals):
        ax.text(i, v + ylim * 0.02, fmt % v, ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(xs, fontsize=6.3)
    ax.set_ylim(0, ylim); ax.set_title(title, fontsize=7.5, loc="left", pad=3)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
bars(axs[0, 0], ["25%", "50%", "100%"], [0.535, 0.553, 0.552], "(a) Training data used", 0.8)
bars(axs[0, 1], ["0.93M", "1.52M", "3.41M"], [0.552, 0.584, 0.647], "(b) Model parameters", 0.8)
ax = axs[1, 0]
ax.bar(np.arange(5), [0.001, 0.026, 0.019, 0.035, 0.030], width=0.55, color=BLUE)
ax.set_xticks(np.arange(5)); ax.set_xticklabels(["Urb.", "Farm", "Des.", "For.", "Wat."], fontsize=6.3)
ax.set_ylim(0, 0.8); ax.set_title("(c) Specialist minus general", fontsize=7.5, loc="left", pad=3)
ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
ax.text(2, 0.12, "all between +0.001 and +0.035", ha="center", va="bottom", fontsize=6.3, color=INK)
axs[0, 0].set_ylabel("Gain over bicubic (dB)"); axs[1, 0].set_ylabel("Difference (dB)")
ax = axs[1, 1]
regs = ["Hyd.", "Har.", "Bik.", "Kan.", "Pul."]
seen, unseen = [0.42, 1.60, 0.70, 0.41, 0.84], [0.41, 1.37, 0.63, 0.41, 0.79]
x = np.arange(5)
ax.bar(x - 0.2, seen, width=0.36, color=BLUE, label="Seen in training")
ax.bar(x + 0.2, unseen, width=0.36, color=ORANGE, label="Never seen")
ax.set_xticks(x); ax.set_xticklabels(regs, fontsize=6.3); ax.set_ylim(0, 2.0)
ax.set_title("(d) Held-out regions", fontsize=7.5, loc="left", pad=3)
ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
ax.legend(fontsize=6, frameon=False, loc="upper right", handlelength=1, borderaxespad=0)
ax.set_ylabel("Gain over bicubic (dB)")
fig.tight_layout(h_pad=1.0, w_pad=0.8)
fig.savefig("figs/limit_tests.png"); plt.close(fig)

# ---------------- Fig: the two tasks ----------------
sets = ["NAIP", "Spain\ncrops", "Spain\nurban", "SPOT"]
syn = {"real": [0.154, -0.025, -0.052, 0.009], "synth": [0.745, 1.148, 0.656, 0.434]}
ft = {"real": [0.778, 0.332, 0.430, 0.641], "synth": [-0.689, -0.768, -0.784, -0.805]}
fig, axs = plt.subplots(1, 2, figsize=(W, 2.45), sharey=True)
for ax, key, title in ((axs[0], "synth", "(a) Synthetic task\n40 m → 10 m"), (axs[1], "real", "(b) Real task\n10 m → real 2.5 m")):
    x = np.arange(4)
    for off, vals, col, lab in ((-0.2, syn[key], BLUE, "Trained on synthetic pairs"), (0.2, ft[key], ORANGE, "Fine-tuned on real pairs")):
        ax.bar(x + off, vals, width=0.36, color=col, label=lab)
        for i, v in enumerate(vals):
            ax.text(i + off, v + (0.04 if v >= 0 else -0.04), "%+.2f" % (v + (1e-9 if v >= 0 else -1e-9)), ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=5.6, color=INK)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(sets, fontsize=6.3); ax.tick_params(axis="x", length=0)
    ax.set_title(title, fontsize=7.5, loc="left", pad=3)
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
axs[0].set_ylim(-1.1, 1.45); axs[0].set_ylabel("PSNR gain over bicubic (dB)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.53, -0.07), handlelength=1)
fig.tight_layout(w_pad=0.6)
fig.savefig("figs/two_tasks.png"); plt.close(fig)
print("figures written with font", serif[0])
