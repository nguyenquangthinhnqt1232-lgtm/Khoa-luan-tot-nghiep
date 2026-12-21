"""08_robustness_figure.py - Hình độ nhạy của ngưỡng gộp tự động θ_U (dữ liệu: data/robustness_d1.json)."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "stix"
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": SURF})
r = json.load(open("./data/robustness_d1.json"))
sw = r["threshold_sweep"]; x = np.arange(len(sw)); lab = [(f"{s['theta_U']:.2f}" if round(s['theta_U'], 2) == s['theta_U'] else f"{s['theta_U']:g}").replace(".", ",") for s in sw]
fig, ax = plt.subplots(figsize=(9, 3.9))
for key, name, col in [("precision", "Precision", CAT[0]), ("recall", "Recall", CAT[1]), ("f1", "F1-Score", CAT[2])]:
    y = [s[key] for s in sw]
    ax.plot(x, y, color=col, lw=2, marker="o", ms=5, markeredgecolor=SURF, markeredgewidth=1.2, label=name)
    ax.text(x[-1] + .25, y[-1], name, color=INK2, fontsize=9, va="center")
full = [e for e in r["reviewer_error"] if e["reviewer_error"] == 0][0]["f1"]
ax.axhline(full, color=MUTED, lw=1.2, ls="--")
ax.text(len(sw) - 4.0, full - .012, f"F1 khi bổ sung duyệt thủ công\ncác cặp vùng REVIEW: {full:.3f}".replace(".", ","), color=INK2, fontsize=9, va="top")
i86 = [s["theta_U"] for s in sw].index(0.86)
ax.axvline(i86, color=AXIS, lw=1, ls=":")
s86 = sw[i86]
ax.annotate(f"$\\theta_U$ = 0,86 (chọn):\nP = {s86['precision']:.3f}; R = {s86['recall']:.3f}; F1 = {s86['f1']:.3f}".replace(".", ","), (i86, s86["recall"]), xytext=(1.0, .70), fontsize=9, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=.8))
from matplotlib.ticker import FuncFormatter
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
ax.set_xticks(x, lab); ax.set_xlim(-.3, len(sw) + .9); ax.set_ylim(.55, 1.02)
ax.set_xlabel("Ngưỡng gộp tự động $\\theta_U$"); ax.set_ylabel("Giá trị chỉ số"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="lower left", ncol=3, fontsize=9)
fig.tight_layout(); fig.savefig("./figures/hinh_do_nhay_nguong.png", dpi=200); plt.close()
print("ok")
