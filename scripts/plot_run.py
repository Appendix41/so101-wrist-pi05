"""Generate the run figure from the two public CSVs (matplotlib only)."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[1]
GREEN, PLUM, INK, MUTED, GRID = "#087568", "#874e83", "#192923", "#53615c", "#d9e4df"


def read(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(f))


def main():
    episodes, scores = read("episodes.csv"), read("validation.csv")
    x = [int(r["episode"]) for r in episodes]
    y = [int(r["frames"]) / 30 for r in episodes]
    steps = [int(r["step"]) / 1000 for r in scores]
    loss = [float(r["eval_loss"]) for r in scores]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.8, 3.6), dpi=160, facecolor="#f7faf8")
    fig.subplots_adjust(left=.065, right=.97, bottom=.19, top=.70, wspace=.28)
    for ax in (a, b):
        ax.set_facecolor(fig.get_facecolor())
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=10)
        ax.grid(axis="y", linewidth=.8, color=GRID)
        ax.set_axisbelow(True)
    fig.text(.065, .90, "01   COLLECTION", color=GREEN, weight="bold", fontsize=10)
    fig.text(.065, .78, "Duration per demonstration", weight="bold", fontsize=16)
    fig.text(.575, .90, "02   VALIDATION", color=PLUM, weight="bold", fontsize=10)
    fig.text(.575, .78, "Held-out flow-matching loss", weight="bold", fontsize=16)
    a.bar(x, y, width=.78, color=[GREEN if r["split"] == "train" else PLUM for r in episodes])
    a.set(xlim=(-1, 51), ylim=(0, 30), xticks=[0, 10, 20, 30, 40, 50], yticks=[0, 10, 20, 30],
          xlabel="Episode index", ylabel="Seconds")
    a.legend([Line2D([], [], color=c, lw=4) for c in (GREEN, PLUM)], ["Train", "Held out"],
             loc="upper right", fontsize=8, ncol=2, frameon=False, handlelength=1)
    b.plot(steps, loss, color=PLUM, linewidth=2.5, marker="o", ms=5,
           markeredgewidth=1.2, markeredgecolor="white")
    b.set(xlim=(.25, 5.25), ylim=(.042, .072), xticks=[.5, 1, 2, 3, 4, 5],
          yticks=[.045, .055, .065], xlabel="Optimizer steps (thousands)")
    b.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    b.annotate(f"{loss[-1]:.4f}", (steps[-1], loss[-1]), xytext=(-2, -14),
               textcoords="offset points", ha="right", color=PLUM, size=10, weight="bold")
    fig.savefig(ROOT / "docs/assets/run.png", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
