"""Draw learning as a walk downhill, the strongest words, and the effect of a careless test."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .evaluate import load  # noqa: E402
from .features import Features  # noqa: E402
from .model import LogisticRegression, loss_and_gradient  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})


def downhill(shrink):
    """Left: a real but tiny model with only two numbers to learn. Right: the full model, with 79,225 numbers."""
    texts, y = load("train")
    f = Features(pairs=False)
    f.names, f.index = ["good", "bad"], {"good": 0, "bad": 1}
    keep = [i for i, t in enumerate(texts) if {"good", "bad"} & set(t.split())]
    X, small_y = f.transform([texts[i] for i in keep]), y[keep].astype(float)
    model = LogisticRegression(1e-3, 60, momentum=False).fit(X, small_y)
    a, b = np.linspace(-0.6, 2.6, 70), np.linspace(-3.4, 0.6, 70)
    z = np.array([[loss_and_gradient(np.array([i, j]), model.b, X, small_y, 1e-3)[0] for i in a] for j in b])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[1.2, 1])
    shades = left.contourf(a, b, z, levels=18, cmap="Blues", alpha=0.75)
    left.plot(*np.array(model.path).T, marker="o", ms=4, lw=1.2, color=ORANGE)
    left.plot(0, 0, marker="s", color="black", ms=7)
    left.annotate("start: both 0", (0, 0), xytext=(8, 6), textcoords="offset points")
    left.annotate(f"after 60 steps:\ngood {model.w[0]:+.1f}, bad {model.w[1]:+.1f}", model.path[-1], xytext=(-95, -42), textcoords="offset points")
    left.set(xlabel="number for “good”", ylabel="number for “bad”", title="Two numbers: each dot is one step downhill")
    fig.colorbar(shades, label="loss (how wrong the answers are)")

    X = Features().fit(texts).transform(texts)
    for momentum, colour, name in ((False, ORANGE, "plain steps"), (True, BLUE, "with momentum")):
        h = LogisticRegression(shrink, 300, momentum).fit(X, y).history
        right.plot(h, color=colour, lw=2)
        right.annotate(f"{name}: {h[-1]:.2f}", (300, h[-1]), xytext=(-108, 26 if not momentum else 14), textcoords="offset points", color=colour)
    right.set(xlabel="Step", ylabel="Loss", title="All 79,225 numbers: momentum is much faster", ylim=(0.2, 0.72))
    fig.tight_layout()
    fig.savefig("images/downhill.png")


def main():
    m = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
    downhill(m["shrink"])

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7))
    for ax, side, colour in zip(axes, ("negative", "positive"), (ORANGE, BLUE)):
        rows = m["strongest"][side][:12][::-1]
        bars = ax.barh([n for n, _ in rows], [v for _, v in rows], color=colour, height=0.7)
        ax.bar_label(bars, fmt="%+.1f", padding=3, fontsize=8)
        ax.set_title(f"Strongest {side} words")
        ax.margins(x=0.15)
    axes[0].yaxis.tick_right()
    axes[0].spines[["left", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/words.png")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), width_ratios=[1.1, 1])
    s = str(m["shrink"])
    rows = [("Real test:\nnew sentences", m["test"]["logistic regression, words and pairs"]["accuracy"], GREEN),
            ("Careful check:\nwhole sentences held out", m["tuning"]["whole sentences held out"][s], BLUE),
            ("Careless check:\nrandom snippets held out", m["tuning"]["random snippets held out"][s], ORANGE)]
    bars = a.barh([r[0] for r in rows], [r[1] * 100 for r in rows], color=[r[2] for r in rows], height=0.6)
    a.bar_label(bars, fmt="%.1f%%", padding=4)
    a.set(xlim=(0, 112), xlabel="Accuracy of the same model", title="A careless check looks 11 points better")
    c = m["learning_curve"]
    for name, colour in (("Naive Bayes", GREY), ("logistic regression", BLUE)):
        mid, low, high = (np.array([r[i] for r in c[name]]) * 100 for i in range(3))
        b.plot(c["sizes"], mid, marker="o", color=colour, label=name)
        b.fill_between(c["sizes"], low, high, color=colour, alpha=0.15)
    b.set_xscale("log")
    b.set(xlabel="Snippets used for training", ylabel="Test accuracy (%)", title="More data helps, then flattens out")
    b.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("results/scores.png")


if __name__ == "__main__":
    main()
