"""10_ch4_stats.py - Số liệu cho Chương 4: phân bổ chiết khấu theo phân khúc, hiện tượng "rời bỏ giả"
khi xác định rời bỏ theo từng kênh, quy mô tệp đối tượng của các kịch bản. Kết quả: data/ch4_stats.json"""
import pandas as pd, numpy as np, json

D = "./data"; T0 = pd.Timestamp("2026-06-30")
CH = ["POS", "FANPAGE", "SHOPEE", "TIKTOK"]
seg = pd.read_parquet(f"{D}/gold/customer_segment.parquet")
idm = pd.read_parquet(f"{D}/silver/identity_map.parquet")
key = dict(zip(zip(idm.channel, idm.src_id), idm.golden_id))
od = []
for c in CH:
    d = pd.read_csv(f"{D}/bronze/{c.lower()}_orders.csv", parse_dates=["order_date"]); d["channel"] = c; od.append(d)
od = pd.concat(od, ignore_index=True)
od["golden_id"] = [key[(c, r)] for c, r in zip(od.channel, od.record_id)]
od = od[(od.status == "COMPLETED") & od.golden_id.isin(seg.index)].copy()       # chỉ khách thuộc tập phân tích
od["net"] = od.gross_amount - od.discount_amount - od.return_amount
od["cluster"] = od.golden_id.map(seg.cluster)
out = {}

# (1) Phân bổ chiết khấu theo phân khúc: 30 tháng và 12 tháng gần nhất
g = od.groupby("cluster").agg(disc=("discount_amount", "sum"), net=("net", "sum"), gross=("gross_amount", "sum"))
g["disc_share"] = g.disc / g.disc.sum() * 100; g["net_share"] = g.net / g.net.sum() * 100; g["disc_rate"] = g.disc / g.gross * 100
out["disc_by_seg"] = g.round(4).reset_index().to_dict("records"); out["disc_total"] = float(g.disc.sum())
l12 = od[od.order_date > T0 - pd.DateOffset(months=12)].groupby("cluster").agg(disc=("discount_amount", "sum"), net=("net", "sum")) / 1e9
out["disc12"] = l12.round(3).reset_index().to_dict("records")

# (2) "Rời bỏ giả": khách không mua tại một kênh > 180 ngày nhưng vẫn mua ở kênh khác trong 90 ngày gần nhất
last_any = od.groupby("golden_id").order_date.max()
for c in CH:
    lc = od[od.channel == c].groupby("golden_id").order_date.max()
    churn = lc[(T0 - lc).dt.days > 180]
    other = od[(od.channel != c) & od.golden_id.isin(churn.index)].groupby("golden_id").order_date.max()
    false = other[(T0 - other).dt.days <= 90]
    out[f"falsechurn_{c}"] = dict(buyers=int(len(lc)), churn_by_channel=int(len(churn)), false=int(len(false)))
od["acct"] = od.channel + "_" + od.record_id.astype(str)
la = od.groupby("acct").agg(last=("order_date", "max"), gid=("golden_id", "first"))
ca = la[(T0 - la["last"]).dt.days > 180]
fa = ca[(T0 - ca.gid.map(last_any)).dt.days <= 90]
out["acct_churn"] = dict(n=int(len(ca)), false=int(len(fa)), false_gid=int(fa.gid.nunique()))

# (3) Quy mô tệp đối tượng và kênh chính của từng phân khúc
prim = seg[[f"share_{c}" for c in CH]].idxmax(axis=1).str.replace("share_", "")
for cl in ["C2", "C3", "C5"]: out[f"{cl.lower()}_primary"] = prim[seg.cluster == cl].value_counts().to_dict()
out["c5_r180"] = int(((seg.cluster == "C5") & (seg.R <= 180)).sum()); out["c2_r180"] = int(((seg.cluster == "C2") & (seg.R <= 180)).sum())
out["sizes"] = dict(K1=int((seg.cluster == "C1").sum()), K2=int(((seg.cluster == "C3") & (seg.n_channels == 1)).sum()),
                    K3=int(((seg.cluster == "C3") & (seg.share_POS > .5)).sum()), K4=int((seg.cluster == "C4").sum()),
                    K5=int((seg.cluster == "C2").sum()), K6=out["c5_r180"], K7=int((seg.R > 180).sum()),
                    due_45_60=int(((seg.R >= 45) & (seg.R <= 60)).sum()), risk_121_180=int(((seg.R > 120) & (seg.R <= 180)).sum()))
# doanh thu thuần theo phân khúc x kênh (tỷ đồng) trên tổng doanh thu, dùng cho Hình 4.1
out["net_seg_channel_bn"] = (od.pivot_table(index="cluster", columns="channel", values="net", aggfunc="sum").reindex(columns=CH) / 1e9).round(3).to_dict()
od.assign(month=od.order_date.dt.to_period("M").astype(str)).pivot_table(index="month", columns="channel", values="net", aggfunc="sum").reindex(columns=CH).to_csv(f"{D}/gold/monthly_net_by_channel.csv")
# (4) Cơ chế "rời bỏ giả" thấp ở POS: khách ngừng mua tại cửa hàng > 180 ngày
lp = od[od.channel == "POS"].groupby("golden_id").order_date.max()
n_ch = od.groupby("golden_id").channel.nunique()
pos_churn = lp[(T0 - lp).dt.days > 180]
only_pos = n_ch.reindex(pos_churn.index) == 1
multi_pos = lp.index[n_ch.reindex(lp.index) >= 2]
out["pos_churn"] = dict(
    n=int(len(pos_churn)), only_pos_pct=round(float(only_pos.mean() * 100), 1),
    cluster_pct=(seg.cluster.reindex(pos_churn.index).value_counts(normalize=True) * 100).round(1).to_dict(),
    multi_pos=int(len(multi_pos)),
    multi_pos_return180_pct=round(float(((T0 - lp.reindex(multi_pos)).dt.days <= 180).mean() * 100), 1),
    median_gap_last_any_vs_pos=float((last_any.reindex(multi_pos) - lp.reindex(multi_pos)).dt.days.median()))
json.dump(out, open(f"{D}/ch4_stats.json", "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps(out, indent=1, ensure_ascii=False, default=float))
