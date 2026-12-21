"""04_figures.py - Vẽ các hình 3.9 - 3.13 cho Chương 3 (PNG 200 dpi)."""
import pandas as pd, numpy as np, json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

FIG = "./figures"; os.makedirs(FIG, exist_ok=True)
D = "./data"
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.titlecolor": INK, "axes.titlesize": 10.5})

from matplotlib.ticker import ScalarFormatter, FuncFormatter
def vn(x, nd=2):
    """Định dạng số kiểu Việt Nam: dấu phẩy thập phân, dấu chấm phân tách hàng nghìn."""
    s = f"{x:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".").replace("-", "\u2212")
def _vnfmt(x, pos=None):
    if abs(x) >= 1000 and float(x).is_integer():
        return vn(x, 0)
    s = ("%g" % round(x, 6))
    return s.replace(".", ",").replace("-", "\u2212")
VNF = FuncFormatter(_vnfmt)
def vnaxes(axs):
    for a in np.ravel(axs):
        a.xaxis.set_major_formatter(VNF); a.yaxis.set_major_formatter(VNF)
cr = json.load(open(f"{D}/clustering_results.json"))
seg = pd.read_parquet(f"{D}/gold/customer_segment.parquet")
X = pd.read_parquet(f"{D}/gold/X_log.parquet")
NAMES = {"C1": "C1 Tín đồ đa kênh", "C2": "C2 Thợ săn ưu đãi sàn", "C3": "C3 Trung thành đơn kênh", "C4": "C4 Khám phá đa kênh", "C5": "C5 Mua thưa giá gốc"}

# Hình 3.9 - phân phối trước/sau log
fig, ax = plt.subplots(2, 3, figsize=(9, 5))
lab = {"R": "R gốc, ngày", "F": "F gốc, đơn", "M": "M gốc, triệu đồng"}
for j, v in enumerate("RFM"):
    raw = seg[v].clip(upper=seg[v].quantile(.995)) / (1e6 if v == "M" else 1)
    ax[0, j].hist(raw, bins=60, color=BLUE, edgecolor=SURF, linewidth=.3)
    ax[0, j].set_title(f"{lab[v]} (độ lệch = {vn(cr['skew_raw'][v])})")
    ax[1, j].hist(X[v], bins=60, color=BLUE, edgecolor=SURF, linewidth=.3)
    ax[1, j].set_title(f"ln(1 + {v}) (độ lệch = {vn(cr['skew_log'][v])})")
    for a in ax[:, j]: a.set_ylabel("Số khách hàng" if j == 0 else ""); a.grid(axis="x", visible=False)
vnaxes(ax)
fig.tight_layout(); fig.savefig(f"{FIG}/hinh_3_10_phan_phoi_log.png", dpi=200); plt.close()

# Hình 3.10 - 4 chỉ số theo K (small multiples, không dùng trục kép)
k = pd.DataFrame(cr["k_selection"])
fig, ax = plt.subplots(2, 2, figsize=(9, 5.6))
spec = [("WCSS", "WCSS (Elbow) - càng gấp khúc càng tốt"), ("silhouette", "Silhouette - càng lớn càng tốt"),
        ("DBI", "Davies–Bouldin - càng nhỏ càng tốt"), ("CH", "Calinski–Harabasz - càng lớn càng tốt")]
for a, (col, t) in zip(ax.flat, spec):
    a.plot(k.K, k[col], color=BLUE, lw=2, marker="o", ms=5, markeredgecolor=SURF, markeredgewidth=1.5)
    sel = k[k.K == 5].iloc[0]
    a.plot([5], [sel[col]], marker="o", ms=10, color=ORANGE, markeredgecolor=SURF, markeredgewidth=2, zorder=5)
    a.annotate(f"K = 5: {vn(sel[col], 3)}" if col in ("silhouette", "DBI") else f"K = 5: {vn(sel[col], 0)}", (5, sel[col]), textcoords="offset points",
               xytext=(8, 8), fontsize=9, color=INK)
    a.set_title(t); a.set_xticks(range(2, 11)); a.set_xlabel("Số cụm K"); a.grid(axis="x", visible=False)
vnaxes(ax)
fig.tight_layout(); fig.savefig(f"{FIG}/hinh_3_11_chon_K.png", dpi=200); plt.close()

# Hình 3.11 - PCA 2D, small multiples: mỗi ô làm nổi một cụm trên nền xám
Z = StandardScaler().fit_transform(X); pca = PCA(2, random_state=0).fit(Z); P2 = pca.transform(Z)
rng = np.random.default_rng(0); idx = rng.choice(len(P2), min(15000, len(P2)), replace=False)
fig, ax = plt.subplots(1, 5, figsize=(12, 3), sharex=True, sharey=True)
for a, c in zip(ax, sorted(NAMES)):
    m = seg.cluster.values[idx] == c
    a.scatter(P2[idx][~m, 0], P2[idx][~m, 1], s=2, color="#d6d5cf", lw=0, rasterized=True)
    a.scatter(P2[idx][m, 0], P2[idx][m, 1], s=2.5, color=BLUE, lw=0, rasterized=True)
    a.set_title(NAMES[c], fontsize=9.5); a.grid(False)
ax[0].set_ylabel(f"PC2 ({vn(pca.explained_variance_ratio_[1]*100, 1)}%)")
for a in ax: a.set_xlabel(f"PC1 ({vn(pca.explained_variance_ratio_[0]*100, 1)}%)")
vnaxes(ax)
fig.tight_layout(); fig.savefig(f"{FIG}/hinh_3_12_pca_cum.png", dpi=200); plt.close()
json.dump(dict(pca_var=pca.explained_variance_ratio_.tolist(), loadings=pd.DataFrame(pca.components_, columns=list("RFMCV")).round(3).to_dict("records")),
          open(f"{D}/pca.json", "w"))

# Hình 3.12 - heatmap tâm cụm (Z-score), thang phân kỳ xanh - xám - đỏ
cz = pd.DataFrame(cr["centroids_z"]).set_index("cluster_raw" if "cluster_raw" in cr["centroids_z"][0] else "index")
cz.index = [NAMES[i] for i in cz.index]
cmap = LinearSegmentedColormap.from_list("div", ["#184f95", "#86b6ef", "#f0efec", "#f0a3a2", "#b8312f"])
fig, ax = plt.subplots(figsize=(7.5, 3.4))
im = ax.imshow(cz.values, cmap=cmap, vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(5), ["R\n(gần đây)", "F\n(tần suất)", "M\n(giá trị)", "C\n(đa dạng kênh)", "V\n(phụ thuộc\nkhuyến mãi)"]); ax.set_yticks(range(5), cz.index)
for i in range(5):
    for j in range(5):
        v = cz.values[i, j]
        if v < -.3:   # hoa văn chấm cho ô thấp hơn trung bình: phân biệt được khi in đen trắng
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="...", edgecolor=(1, 1, 1, .6), linewidth=0))
        elif v > .3:  # hoa văn gạch chéo cho ô cao hơn trung bình
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", edgecolor=(1, 1, 1, .6), linewidth=0))
        ax.text(j, i, f"{v:+.2f}".replace(".", ",").replace("-", "−"), ha="center", va="center", fontsize=9, color="white" if abs(v) > 1.2 else INK,
                bbox=dict(boxstyle="square,pad=.2", fc=cmap((v + 2) / 4), ec="none"))
ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]
cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02); cb.set_label("Z-score so với trung bình", color=INK2); cb.outline.set_visible(False); cb.ax.yaxis.set_major_formatter(VNF)
fig.tight_layout(); fig.savefig(f"{FIG}/hinh_3_13_tam_cum.png", dpi=200); plt.close()

# Hình 3.13 - tỷ trọng khách hàng vs tỷ trọng doanh thu
pr = pd.DataFrame(cr["profile"]).set_index("cluster")
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(5); w = .36
b1 = ax.bar(x - w / 2 - .01, pr.share_customers, w, color=BLUE, label="Tỷ trọng khách hàng (%)")
b2 = ax.bar(x + w / 2 + .01, pr.share_revenue, w, color=ORANGE, label="Tỷ trọng doanh thu (%)")
for bars in (b1, b2):
    for r_ in bars: ax.text(r_.get_x() + r_.get_width() / 2, r_.get_height() + .6, f"{r_.get_height():.1f}", ha="center", fontsize=8.5, color=INK2)
ax.set_xticks(x, [NAMES[i] for i in pr.index], fontsize=9); ax.set_ylabel("%"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper right"); fig.tight_layout(); fig.savefig(f"{FIG}/hinh_3_14_ty_trong.png", dpi=200); plt.close()

# Hình 3.14 - Kết quả ER: P/R/F1
er = json.load(open(f"{D}/er_results.json"))["results"]
lbls = ["B1 Tuyệt đối", "B2 Luật mờ", "Đề xuất (tự động)", "Đề xuất (+ duyệt)"]
fig, ax = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
for a, m in zip(ax, ["precision", "recall", "f1"]):
    vals = [r[m] for r in er]
    a.barh(range(4), vals, color=[MUTED, MUTED, BLUE, BLUE], height=.6)
    for i, v in enumerate(vals): a.text(v + .01, i, f"{v:.3f}", va="center", fontsize=9, color=INK2)
    a.set_title({"precision": "Precision", "recall": "Recall", "f1": "F1-Score"}[m]); a.set_xlim(0, 1.15); a.grid(axis="y", visible=False)
ax[0].set_yticks(range(4), lbls); ax[0].invert_yaxis()
fig.tight_layout(); fig.savefig(f"{FIG}/hinh_3_9_ket_qua_er.png", dpi=200); plt.close()
print(os.listdir(FIG))
