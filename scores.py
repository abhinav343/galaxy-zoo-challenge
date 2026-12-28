"""Recompute the results from the downloaded run outputs and the contest's label file.

    python scores.py training_solutions_rev1.zip out_stage1 out_stage2

out_stage1 holds a_resnet and b_effnet, out_stage2 holds c_resnet and d_effnet (*_val.npy and *.json).
Writes results/scores.csv, results/training.csv and docs/training.png.
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import gz

labels, stage1, stage2 = sys.argv[1:4]
MODELS = {"a_resnet": (stage1, 1, "ResNet-50d"), "b_effnet": (stage1, 1, "EfficientNetV2-S"),
          "c_resnet": (stage2, 2, "ResNet-50d"), "d_effnet": (stage2, 2, "EfficientNetV2-S")}
IMAGES = {1: 55420, 2: 95407}  # training images per epoch; stage 2 adds half of the test images

# the same hold-out split as gz.prepare
y = pd.read_csv(labels).sort_values("GalaxyID").iloc[:, 1:].to_numpy(np.float32)
order = np.random.default_rng(gz.SEED).permutation(len(y))
val = np.zeros(len(y), bool)
val[order[:int(round(len(y) * gz.VAL_FRACTION))]] = True
y = y[val]

pred = {t: np.load(f"{d}/{t}_val.npy") for t, (d, _, _) in MODELS.items()}
weights = gz.blend_weights(list(pred.values()), y)
rows = [dict(model=name, stage=s, holdout=gz.rmse(pred[t], y), weight=w)
        for (t, (_, s, name)), w in zip(MODELS.items(), weights)]
for name, tags in [("stage 1 blend", ["a_resnet", "b_effnet"]), ("stage 2 networks only", ["c_resnet", "d_effnet"]),
                   ("final blend", list(MODELS))]:
    rows.append(dict(model=name, holdout=gz.cross_fitted([pred[t] for t in tags], y)))
scores = pd.DataFrame(rows).astype({"stage": "Int64"}).round({"holdout": 5, "weight": 3})
scores.to_csv("results/scores.csv", index=False, lineterminator="\n")
print(scores.to_string(index=False))

per_galaxy = ((sum(w * p for w, p in zip(weights, pred.values())) - y) ** 2).mean(1)
rng = np.random.default_rng(0)
boot = [np.sqrt(per_galaxy[rng.integers(0, len(per_galaxy), len(per_galaxy))].mean()) for _ in range(2000)]
print(f"uncertainty of the hold-out score from which galaxies are in it: {np.std(boot):.5f}")

hist = pd.concat([pd.DataFrame(json.load(open(f"{d}/{t}.json"))["history"]).assign(model=name, stage=s)
                  for t, (d, s, name) in MODELS.items()])
hist["million_images"] = hist.epoch * hist.stage.map(IMAGES) / 1e6
hist = hist[["model", "stage", "epoch", "million_images", "train", "holdout"]].round(5)
hist.to_csv("results/training.csv", index=False, lineterminator="\n")

INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, dpi=160)
for ax, name in zip(axes, ["ResNet-50d", "EfficientNetV2-S"]):
    for s, colour in [(1, "#257de0"), (2, "#f47230")]:
        h = hist[(hist.model == name) & (hist.stage == s)]
        ax.plot(h.million_images, h.holdout, color=colour, lw=2, solid_capstyle="round", label=f"Stage {s}")
    ax.set_title(name, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training images seen (millions)", color=SOFT)
    ax.set_xlim(0, 5.6)
    ax.set_ylim(0.07, 0.115)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=SOFT, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
last = hist[(hist.model == "EfficientNetV2-S") & (hist.stage == 1)].dropna().iloc[-1]
axes[1].plot(last.million_images, last.holdout, "o", ms=8, color="#257de0", mec="white", mew=2)
axes[1].annotate("no valid score after this:\n30 images overflow", (last.million_images, last.holdout), (2.95, 0.0885),
                 color=SOFT, fontsize=9, arrowprops=dict(arrowstyle="-", color=SOFT, lw=0.8, shrinkB=5))
axes[0].set_ylabel("Hold-out error, one view per image", color=SOFT)
axes[0].legend(frameon=False, loc="upper right", labelcolor=INK)
fig.tight_layout()
fig.savefig("docs/training.png")
