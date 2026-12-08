"""Plot the channel-frequency summaries retained in the two FFN JSON reports."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
REPORTS = [
    json.loads((ROOT / "evidence" / name).read_text(encoding="utf-8"))
    for name in ("stock_init_cpu.json", "stock_18310_cpu.json")
]


def rates(report):
    return np.stack([
        np.stack([
            np.asarray(layer["positive_counts"], dtype=np.float64) / layer["positions"]
            for layer in panel["layers"]
        ])
        for panel in report["panels"]
    ])


for report in REPORTS:
    assert report["dtype"] == "torch.float32" and report["device"] == "cpu"
    assert report["state_unchanged"] and report["ordinary_logits_exact_with_and_without_hooks"]
    for panel in report["panels"]:
        assert [layer["layer"] for layer in panel["layers"]] == list(range(1, 19))
        for layer in panel["layers"]:
            counts = np.asarray(layer["positive_counts"])
            assert counts.shape == (3072,) and np.all(counts <= layer["positions"])

init, final = map(rates, REPORTS)
assert init.shape == final.shape == (2, 18, 3072)
assert [p["rows"] for p in REPORTS[0]["panels"]] == [p["rows"] for p in REPORTS[1]["panels"]]

fig, axes = plt.subplots(3, 2, figsize=(14, 11), layout="constrained")

ax = axes[0, 0]
for data, label, color in ((init, "initialization", "C0"), (final, "18,310 updates", "C1")):
    ax.hist(data.ravel(), bins=np.linspace(0, 1, 51), density=True, histtype="step", lw=1.5,
            label=label, color=color)
ax.set(title="Channel activation-frequency histogram", xlabel="Positive positions / N",
       ylabel="Density")
ax.legend()
ax.grid(alpha=0.2)

ax = axes[0, 1]
im = ax.imshow(final[0], aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap="magma")
ax.set(title="Layer × neuron frequency · final P1", xlabel="Neuron within layer", ylabel="Layer")
ax.set_yticks(range(18), labels=range(1, 19))
fig.colorbar(im, ax=ax, label="Activation frequency")

ax = axes[1, 0]
snapshots = np.stack((init[0].ravel(), init[1].ravel(), final[0].ravel(), final[1].ravel()))
im = ax.imshow(snapshots, aspect="auto", interpolation="nearest", vmin=0, vmax=1,
               cmap="magma", rasterized=True)
ax.set(title="Neuron × observed checkpoint/panel", xlabel="Layer-major neuron index",
       ylabel="Snapshot")
ax.set_yticks(range(4), labels=("init P1", "init P2", "final P1", "final P2"))
for boundary in range(3072, 55296, 3072):
    ax.axvline(boundary - 0.5, color="white", lw=0.25, alpha=0.5)
fig.colorbar(im, ax=ax, label="Activation frequency")

ax = axes[1, 1]
edges = (0, 0.001, 0.01, 1.000001)
labels = ("<0.1%", "0.1–1%", "≥1%")
start = np.digitize(init[0].ravel(), edges[1:-1], right=False)
end = np.digitize(final[0].ravel(), edges[1:-1], right=False)
transition = np.zeros((3, 3), dtype=np.int64)
np.add.at(transition, (start, end), 1)
im = ax.imshow(transition, cmap="Blues")
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{transition[i, j]:,}", ha="center", va="center")
ax.set(title="Init → final frequency bands · P1 (exploratory thresholds)",
       xlabel="Final category", ylabel="Initialization category",
       xticks=range(3), xticklabels=labels, yticks=range(3), yticklabels=labels)
fig.colorbar(im, ax=ax, label="Neurons")

ax = axes[2, 0]
tokens = np.array([0, REPORTS[1]["completed_updates"]])
for panel in range(2):
    sparsity = 1 - np.array([init[panel].mean(), final[panel].mean()])
    ax.plot(tokens, sparsity, marker="o", label=f"P{panel + 1}")
ax.set(title="Element sparsity at observed endpoints only", xlabel="Completed updates",
       ylabel="Zero fraction (1 − positive fraction)", ylim=(0, 1))
ax.legend()
ax.grid(alpha=0.2)

axes[2, 1].axis("off")
axes[2, 1].text(
    0, 1,
    "Limits\n"
    "• Two fixed 8,192-position panels; document IDs unavailable.\n"
    "• Only initialization and final checkpoint; no temporal history.\n"
    "• Threshold transition uses post-hoc exploratory bands.\n"
    "• No per-token vectors, magnitudes, gradients, updates, contexts,\n"
    "  output-contribution vectors, or evaluation ablations.\n"
    "• Frequency is ReLU² preactivation positivity (z > 0).",
    va="top", fontsize=11, linespacing=1.7,
)

fig.suptitle("MiniPLE stock FFN · CPU FP32 · seed 1337", fontsize=15)
out = ROOT / "figures" / "existing_frequency_diagnostics.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=180)
print(out)
