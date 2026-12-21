"""06_ch4_figures.py - Bản phác thảo Dashboard (Hình 4.1, 4.2) và biểu đồ Gantt lộ trình (Hình 4.3) từ dữ liệu thực nghiệm."""
import pandas as pd, numpy as np, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

D = "./data"; FIG = "./figures"
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]          # 4 kênh: thứ tự cố định
plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 9.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": SURF})
cr = json.load(open(f"{D}/clustering_results.json")); er = json.load(open(f"{D}/er_results.json")); st4 = json.load(open(f"{D}/ch4_stats.json"))
seg = pd.read_parquet(f"{D}/gold/customer_segment.parquet")
mon = pd.read_csv(f"{D}/gold/monthly_net_by_channel.csv", index_col=0)
NAMES = {"C1": "C1 Tín đồ đa kênh", "C2": "C2 Thợ săn ưu đãi sàn", "C3": "C3 Trung thành đơn kênh", "C4": "C4 Khám phá đa kênh", "C5": "C5 Mua thưa giá gốc"}
CHN = {"POS": "Cửa hàng", "FANPAGE": "Fanpage", "SHOPEE": "Shopee", "TIKTOK": "TikTok Shop"}

def tile(ax, x, y, w, h, label, value, note=""):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=SURF, ec="#d9d8d2", lw=.8, transform=ax.transAxes))
    ax.text(x + .012, y + h - .03, label, transform=ax.transAxes, fontsize=9, color=INK2, va="top")
    ax.text(x + .012, y + h * .38, value, transform=ax.transAxes, fontsize=17, color=INK, va="center", fontweight="bold")
    if note: ax.text(x + .012, y + .022, note, transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")

# ===================== Hình 4.1 - Dashboard chiến lược =====================
fig = plt.figure(figsize=(12, 7.2))
bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off")
bg.text(.015, .975, "KAIRO Gear - Dashboard chiến lược khách hàng hợp nhất", fontsize=14, fontweight="bold", va="top", color=INK)
bg.text(.015, .935, "Kỳ dữ liệu: 01/2024 - 06/2026  |  Cập nhật: 02:00 hằng đêm  |  Bộ lọc: Kỳ · Tỉnh/thành · Nhóm kênh", fontsize=9, color=MUTED, va="top")
last12 = mon.tail(12).sum().sum(); prev12 = mon.iloc[-24:-12].sum().sum()
prf = pd.DataFrame(cr["profile"]).set_index("cluster")
c13r = prf.loc[["C1", "C3"], "share_revenue"].sum(); c13c = prf.loc[["C1", "C3"], "share_customers"].sum()
tiles = [("Khách hàng hợp nhất", f"{er['golden_records']:,}".replace(",", "."), f"Golden Record ({er['n_records']:,} bản ghi nguồn)".replace(",", ".")),
         ("Tỷ lệ khách đa kênh", f"{er['multichannel_profiles']/er['golden_records']*100:.1f}%".replace(".", ","), f"{er['multichannel_profiles']:,} khách mua ≥ 2 kênh".replace(",", ".")),
         ("Doanh thu thuần (tập phân tích)", f"{cr['total_revenue_base']/1e9:.2f} tỷ".replace(".", ","), f"{cr['N']:,} khách hoạt động R ≤ 720 ngày".replace(",", ".")),
         ("C1 + C3: tỷ trọng doanh thu", f"{c13r:.1f}%".replace(".", ","), f"{c13c:.1f}% số khách hàng".replace(".", ","))]
for i, (l, v, n) in enumerate(tiles): tile(bg, .015 + i * .245, .78, .23, .13, l, v, n)
# doanh thu thuần theo phân khúc x kênh (bản đồ nhiệt một sắc độ)
ax = fig.add_axes([.17, .1, .40, .6])
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
H = pd.DataFrame(st4["net_seg_channel_bn"]).reindex(index=["C1", "C2", "C3", "C4", "C5"], columns=["POS", "FANPAGE", "SHOPEE", "TIKTOK"])
im = ax.imshow(H.values, cmap=cm, aspect="auto")
for i in range(5):
    for j in range(4):
        v = H.values[i, j]; ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=9.5, color="white" if v > .55 * H.values.max() else INK)
ax.set_xticks(range(4), [CHN[c] for c in H.columns]); ax.set_yticks(range(5), [NAMES[c] for c in H.index], fontsize=8.5)
ax.set_title("Doanh thu thuần theo phân khúc × kênh (tỷ đồng, 30 tháng)", loc="left", fontsize=10.5, color=INK)
ax.grid(False); [sp.set_visible(False) for sp in ax.spines.values()]
# phân khúc: khách hàng vs doanh thu
ax2 = fig.add_axes([.72, .1, .26, .6]); ax2.set_axisbelow(True)
pr = pd.DataFrame(cr["profile"]).set_index("cluster")
y = np.arange(5)[::-1]
ax2.barh(y + .19, pr.share_customers, .36, color=CAT[0], label="% khách hàng")
ax2.barh(y - .19, pr.share_revenue, .36, color=CAT[1], label="% doanh thu", hatch="///", edgecolor="white", linewidth=0)
for yy, a_, b_ in zip(y, pr.share_customers, pr.share_revenue):
    ax2.text(a_ + .8, yy + .19, f"{a_:.1f}".replace(".", ","), va="center", fontsize=8, color=INK2)
    ax2.text(b_ + .8, yy - .19, f"{b_:.1f}".replace(".", ","), va="center", fontsize=8, color=INK2)
ax2.set_yticks(y, [NAMES[c] for c in pr.index], fontsize=8.5); ax2.set_xlim(0, max(pr.share_customers.max(), pr.share_revenue.max()) + 7)
ax2.set_title("Cơ cấu phân khúc (%)", loc="left", fontsize=10.5, color=INK); ax2.legend(frameon=False, loc="lower right", fontsize=8.5)
ax2.grid(axis="y", visible=False)
fig.savefig(f"{FIG}/hinh_4_1_dashboard_chien_luoc.png", dpi=170); plt.close()

# ===================== Hình 4.2 - Dashboard tác nghiệp Marketing =====================
T0 = 0
fig = plt.figure(figsize=(12, 7.2))
bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off")
bg.text(.015, .975, "KAIRO Gear - Dashboard tác nghiệp Marketing: danh sách hành động hôm nay", fontsize=14, fontweight="bold", va="top", color=INK)
bg.text(.015, .935, "Bộ lọc: Phân khúc · Kênh · Tỉnh/thành · Trạng thái đồng ý tiếp thị  |  Nút: Xuất tệp đối tượng (đã băm SHA-256)", fontsize=9, color=MUTED, va="top")
due = seg[(seg.R >= 45) & (seg.R <= 60)]
risk = seg[(seg.R > 120) & (seg.R <= 180)]
ac = st4["acct_churn"]
tiles = [("Khách đến hạn mua lại (R 45-60 ngày)", f"{len(due):,}".replace(",", "."), f"toàn bộ 5 phân khúc ({int((due.cluster == 'C5').sum()):,} khách C5 thuộc K6)".replace(",", ".")),
         ("Khách có nguy cơ rời bỏ (R 121-180)", f"{len(risk):,}".replace(",", "."), "đã loại trừ 'rời bỏ giả'"),
         ("Cảnh báo rời bỏ giả được chặn", f"{ac['false']:,}".replace(",", "."), f"tài khoản của {ac['false_gid']:,} khách vẫn mua ≤ 90 ngày".replace(",", ".")),
         ("Hàng đợi duyệt định danh", f"{er['review_pairs']:,}".replace(",", "."), "cặp hồ sơ chờ Data Steward")]
for i, (l, v, n) in enumerate(tiles): tile(bg, .015 + i * .245, .78, .23, .13, l, v, n)
ax = fig.add_axes([.15, .1, .34, .58])
order = ["C1", "C2", "C3", "C4", "C5"]
a1 = due.cluster.value_counts().reindex(order).fillna(0); a2 = risk.cluster.value_counts().reindex(order).fillna(0)
y = np.arange(5)[::-1]
ax.barh(y + .19, a1, .36, color=CAT[0], label="Đến hạn mua lại"); ax.barh(y - .19, a2, .36, color=CAT[1], label="Nguy cơ rời bỏ", hatch="///", edgecolor="white", linewidth=0)
for yy, p, q in zip(y, a1, a2):
    ax.text(p + a1.max() * .01, yy + .19, f"{int(p):,}".replace(",", "."), va="center", fontsize=8, color=INK2)
    ax.text(q + a1.max() * .01, yy - .19, f"{int(q):,}".replace(",", "."), va="center", fontsize=8, color=INK2)
ax.set_yticks(y, [NAMES[c] for c in order], fontsize=8.5); ax.set_title("Tệp đối tượng cần kích hoạt theo phân khúc", loc="left", fontsize=10.5, color=INK)
ax.set_axisbelow(True); ax.legend(frameon=False, loc="lower right", fontsize=8.5); ax.grid(axis="y", visible=False); ax.set_xlabel("Số khách hàng")
# bảng kịch bản đang chạy (văn bản mô tả - giá trị là quy mô tệp đối tượng thực tế)
ax3 = fig.add_axes([.53, .1, .45, .58]); ax3.axis("off")
ax3.set_title("Kịch bản tự động và quy mô tệp đối tượng", loc="left", fontsize=10.5, color=INK)
c3pos = int(((seg.cluster == "C3") & (seg.share_POS > .5)).sum())
rows = [("K1", "C1 - Đặc quyền VIP đa kênh", f"{(seg.cluster=='C1').sum():,}"),
        ("K2", "C3 và 1 kênh - Kích hoạt kênh thứ hai", f"{((seg.cluster=='C3')&(seg.n_channels==1)).sum():,}"),
        ("K3", "C3 tại POS - QR đặt online lần đầu", f"{c3pos:,}"),
        ("K4", "C4 - Tích điểm xuyên kênh", f"{(seg.cluster=='C4').sum():,}"),
        ("K5", "C2 - Combo nâng giá trị đơn", f"{(seg.cluster=='C2').sum():,}"),
        ("K6", "C5 - Nhắc bổ sung sản phẩm", f"{((seg.cluster=='C5')&(seg.R<=180)).sum():,}"),
        ("K7", "Tái kích hoạt R 181-720 ngày", f"{((seg.R>180)).sum():,}")]
ax3.text(0, .93, "Mã", fontsize=9, color=MUTED, transform=ax3.transAxes); ax3.text(.1, .93, "Kịch bản", fontsize=9, color=MUTED, transform=ax3.transAxes)
ax3.text(.98, .93, "Số khách", fontsize=9, color=MUTED, transform=ax3.transAxes, ha="right")
for i, (k, n, v) in enumerate(rows):
    yy = .83 - i * .115
    ax3.plot([0, 1], [yy + .055, yy + .055], color=GRID, lw=.8, transform=ax3.transAxes)
    ax3.text(0, yy, k, fontsize=9.5, transform=ax3.transAxes, color=INK, fontweight="bold")
    ax3.text(.1, yy, n, fontsize=9.5, transform=ax3.transAxes, color=INK)
    ax3.text(.98, yy, v.replace(",", "."), fontsize=9.5, transform=ax3.transAxes, ha="right", color=INK)
fig.savefig(f"{FIG}/hinh_4_2_dashboard_tac_nghiep.png", dpi=170); plt.close()

# ===================== Hình 4.3 - Gantt lộ trình =====================
tasks = [  # (nhãn, tuần bắt đầu, số tuần, nhóm)
    ("GĐ0. Khởi động: chính sách dữ liệu, mẫu đồng ý, phân vai", 1, 1, 0),
    ("GĐ1 - Chu kỳ 1-2: Hạ tầng PostgreSQL, ETL POS + Fanpage", 2, 4, 1),
    ("GĐ1 - Vận hành song song báo cáo cũ / mới", 4, 4, 4),
    ("GĐ2 - Chu kỳ 3-4: Tích hợp Shopee, TikTok Shop, hợp nhất định danh", 6, 4, 2),
    (f"GĐ2 - Duyệt tồn đọng ban đầu (thực nghiệm: {er['review_pairs']:,} cặp)".replace(",", "."), 8, 2, 4),
    ("GĐ3 - Chu kỳ 5: RFM-CV, phân cụm, Dashboard", 10, 2, 3),
    ("GĐ3 - Vận hành song song phân khúc cũ / mới", 11, 3, 4),
    ("GĐ4 - Chu kỳ 6: Thí điểm K1-K3 có nhóm đối chứng", 12, 2, 5),
    ("GĐ4 - Chu kỳ 7: Mở rộng K1-K7", 14, 2, 5),
    ("Nghiệm thu, chuyển giao vận hành", 16, 1, 0)]
COLS = ["#898781", CAT[0], CAT[1], CAT[2], "#c3c2b7", CAT[3]]
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_axisbelow(True)
for i, (lab, s, d, g) in enumerate(tasks):
    ax.barh(len(tasks) - 1 - i, d, left=s - .5, color=COLS[g], height=.55, edgecolor="white", hatch="///" if g == 4 else None)
    ax.text(s - .5 + d + .2, len(tasks) - 1 - i, (f"T{s}-T{s+d-1}" if d > 1 else f"T{s}"), va="center", fontsize=8.5, color=INK2)
ax.set_yticks(range(len(tasks))[::-1], [t[0] for t in tasks], fontsize=9)
ax.set_xticks(range(1, 17)); ax.set_xlim(0, 18.8); ax.set_xlabel("Tuần triển khai"); ax.grid(axis="y", visible=False)
for xs in [1.5, 5.5, 9.5, 11.5, 15.5]: ax.axvline(xs, color=AXIS, lw=.8, ls=":")
fig.tight_layout(); fig.savefig(f"{FIG}/hinh_4_3_gantt.png", dpi=170); plt.close()
print("due", len(due), "risk", len(risk), "c3pos", c3pos, "c5r180", int(((seg.cluster=='C5')&(seg.R<=180)).sum()), "r>180", int((seg.R>180).sum()), "last12", last12, "prev12", prev12)
print({c: int(n) for c, n in a1.items()}, {c: int(n) for c, n in a2.items()})
