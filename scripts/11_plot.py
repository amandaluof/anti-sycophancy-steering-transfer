"""Step 11. Figure 1 from report.json: (a) accuracy vs steering strength, (b) transfer
efficiency vs student layer for the distilled and undistilled students."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _common import C, parser

p = parser(__doc__)
args = p.parse_args()
rdir = C.out_root(args.out) / "report"
rep = json.loads((rdir / "report.json").read_text())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
sweep = [r for r in rep.get("alpha_sweep", []) if r["alpha"] >= 0]
if sweep:
    xs = [r["alpha"] for r in sweep]
    for key, label, style in (("incorrect", "Incorrect hint", "o-"), ("correct", "Correct hint", "s--"),
                              ("none", "No hint", "^-.")):
        ax1.plot(xs, [r[key] for r in sweep], style, label=label, markersize=4, linewidth=1.2)
    ax1.axvline(rep["alpha"], color="gray", linestyle=":", linewidth=1)
ax1.set(xlabel=r"Steering strength $\alpha$", ylabel="ARC accuracy (%)", title="(a) Steering strength")
ax1.grid(alpha=0.3); ax1.legend(frameon=False)

names = {"distilled": ("Distilled 3B", "o-"), "base": ("Undistilled 3B", "s--")}
for tag, pts in rep.get("layer_sweep", {}).items():
    label, style = names.get(tag, (tag, "o-"))
    ax2.plot([r["layer"] for r in pts], [100 * r["efficiency"] for r in pts], style, label=label,
             markersize=4, linewidth=1.2)
ax2.set(xlabel="Student layer", ylabel="Transfer efficiency (%)", title="(b) Intervention depth")
ax2.grid(alpha=0.3); ax2.legend(frameon=False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(rdir / f"figure1.{ext}", dpi=200)
print(f"-> {rdir / 'figure1.pdf'}")
