"""
03_rfmcv_clustering.py
Tầng Gold: xây dựng bảng đặc trưng RFM-CV trên Golden Record, tiền xử lý (log, Z-score),
chọn K (WCSS, Silhouette, DBI, CH), đối chứng K-Means / Ward / DBSCAN / GMM,
giải mã cụm.
"""

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

DATA = os.environ.get("DATA_ROOT", "./data")
BRONZE_DIR = f"{DATA}/bronze"
SILVER_DIR = f"{DATA}/silver"
GOLD_DIR = f"{DATA}/gold"
TRUTH_DIR = f"{DATA}/ground_truth"
os.makedirs(GOLD_DIR, exist_ok=True)
REF_DATE = pd.Timestamp("2026-06-30")
SEED = 42
t_start = time.time()
CHANNELS = ["POS", "FANPAGE", "SHOPEE", "TIKTOK"]

# ---------- 1. Nạp đơn hàng & gắn golden_id ----------
identity_map = pd.read_parquet(f"{SILVER_DIR}/identity_map.parquet")
golden_of = dict(
    zip(zip(identity_map.channel, identity_map.src_id), identity_map.golden_id)
)
orders = []
for channel in CHANNELS:
    frame = pd.read_csv(
        f"{BRONZE_DIR}/{channel.lower()}_orders.csv", parse_dates=["order_date"]
    )
    frame["channel"] = channel
    orders.append(frame)
orders = pd.concat(orders, ignore_index=True)
orders["golden_id"] = [
    golden_of[(c, r)] for c, r in zip(orders.channel, orders.record_id)
]
orders["net"] = orders.gross_amount - orders.discount_amount - orders.return_amount
valid = orders[orders.status == "COMPLETED"].copy()
order_stats = dict(
    total=len(orders),
    completed=len(valid),
    cancelled=int((orders.status == "CANCELLED").sum()),
    returned=int((orders.status == "RETURNED").sum()),
)

# ---------- 2. RFM-CV ----------
by_golden = valid.groupby("golden_id")
feat = pd.DataFrame(
    dict(
        R=(REF_DATE - by_golden.order_date.max()).dt.days,
        F=by_golden.size(),
        M=by_golden.net.sum(),
        V=by_golden.voucher_used.mean(),
    )
)
channel_net = valid.pivot_table(
    index="golden_id", columns="channel", values="net", aggfunc="sum", fill_value=0
).reindex(columns=CHANNELS, fill_value=0)
channel_share = channel_net.div(channel_net.sum(1), axis=0).clip(lower=0)
with np.errstate(divide="ignore", invalid="ignore"):
    entropy = -(channel_share * np.log(channel_share.where(channel_share > 0, 1))).sum(
        1
    ) / np.log(4)
feat["C"] = entropy.clip(0, 1)
feat = feat.join(channel_net.div(channel_net.sum(1), axis=0).add_prefix("share_"))
feat["n_channels"] = (channel_net > 0).sum(1)
golden = pd.read_parquet(f"{SILVER_DIR}/golden_record.parquet")
feat = feat.join(golden[["member_type"]])
n_all = len(golden)
n_buy = len(feat)
exclusions = dict(
    no_completed_order=n_all - n_buy,
    reseller=int((feat.member_type == "SI").sum()),
    inactive_gt_720d=int(((feat.R > 720) & (feat.member_type != "SI")).sum()),
)
base = feat[(feat.member_type != "SI") & (feat.R <= 720) & (feat.M > 0)].copy()
exclusions["non_positive_M"] = int(
    ((feat.M <= 0) & (feat.member_type != "SI") & (feat.R <= 720)).sum()
)
desc_raw = (
    base[["R", "F", "M", "C", "V"]].describe(percentiles=[0.25, 0.5, 0.75, 0.95]).T
)
skew_raw = base[["R", "F", "M", "C", "V"]].skew()

# ---------- 3. Tiền xử lý ----------
X = base[["R", "F", "M", "C", "V"]].copy()
# M giữ nguyên đơn vị đồng: ln(1 + M) nằm trong khoảng 10,1-17,8 (trục Hình PL2.1),
# độ lệch 0,483 (Bảng 3.7). Nếu đổi M sang triệu đồng trước khi lấy log, độ lệch sẽ
# là khoảng 2,08, nên đơn vị phải được giữ cố định khi triển khai.
for col in ["R", "F", "M"]:
    X[col] = np.log1p(X[col])
skew_log = X.skew()
scaler = StandardScaler().fit(X)
Z = scaler.transform(X)
print(f"[features] N={len(base):,}  excl={exclusions}  {time.time() - t_start:.0f}s")

# Tập đánh giá dùng chung cho Silhouette và các thuật toán O(n^2):
# toàn bộ N nếu N <= 20.000, ngược lại lấy mẫu 20.000
rng = np.random.default_rng(SEED)
eval_idx = np.sort(rng.choice(len(Z), min(20_000, len(Z)), replace=False))
Z_eval = Z[eval_idx]
EVAL_ON = (
    "toàn bộ N"
    if len(eval_idx) == len(Z)
    else f"mẫu {len(eval_idx):,}".replace(",", ".")
)

# ---------- 4. Chọn K ----------
k_results = []
models = {}
for k in range(2, 11):
    kmeans = KMeans(k, init="k-means++", n_init=10, random_state=SEED).fit(Z)
    models[k] = kmeans
    k_results.append(
        dict(
            K=k,
            WCSS=float(kmeans.inertia_),
            silhouette=float(silhouette_score(Z_eval, kmeans.labels_[eval_idx])),
            DBI=float(davies_bouldin_score(Z, kmeans.labels_)),
            CH=float(calinski_harabasz_score(Z, kmeans.labels_)),
        )
    )
    print(k_results[-1])
k_results = pd.DataFrame(k_results)
# độ giảm WCSS tương đối & tiêu chí khuỷu (khoảng cách tới đường nối 2 đầu)
wcss = k_results.WCSS.values
k_values = k_results.K.values
k_norm = (k_values - k_values.min()) / (k_values.max() - k_values.min())
wcss_norm = (wcss - wcss.min()) / (wcss.max() - wcss.min())
k_results["elbow_dist"] = np.abs(wcss_norm - (1 - k_norm)) / np.sqrt(2)
k_results["WCSS_drop_pct"] = np.r_[np.nan, -np.diff(wcss) / wcss[:-1] * 100]
print(k_results.round(4))

K = 5
kmeans = models[K]
labels = kmeans.labels_


# ---------- 5. Đối chứng thuật toán (đánh giá trên cùng tập Zs) ----------
def cluster_metrics(X_eval, lbl, name, extra=None):
    mask = lbl != -1
    row = dict(
        algorithm=name,
        n_clusters=int(len(set(lbl[mask]))),
        silhouette=float(silhouette_score(X_eval[mask], lbl[mask])),
        DBI=float(davies_bouldin_score(X_eval[mask], lbl[mask])),
        CH=float(calinski_harabasz_score(X_eval[mask], lbl[mask])),
        noise_pct=float((~mask).mean() * 100),
    )
    if extra:
        row.update(extra)
    return row


comparison = [
    cluster_metrics(
        Z_eval, labels[eval_idx], "K-Means++ (K=5)", dict(fit_on="toàn bộ N")
    )
]
t_fit = time.time()
ward = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(Z_eval)
comparison.append(
    cluster_metrics(
        Z_eval,
        ward.labels_,
        "Phân cấp Ward (K=5)",
        dict(fit_on=EVAL_ON, fit_s=round(time.time() - t_fit, 1)),
    )
)
t_fit = time.time()
gmm = GaussianMixture(K, covariance_type="full", n_init=3, random_state=SEED).fit(Z)
comparison.append(
    cluster_metrics(
        Z_eval,
        gmm.predict(Z_eval),
        "GMM full covariance (K=5)",
        dict(fit_on="toàn bộ N", fit_s=round(time.time() - t_fit, 1)),
    )
)
# DBSCAN: MinPts = 2*d = 10; eps chọn quanh điểm gãy đồ thị k-distance; thử lưới
knn = NearestNeighbors(n_neighbors=10).fit(Z_eval)
k_dist = np.sort(knn.kneighbors(Z_eval)[0][:, -1])
eps_grid = [0.35, 0.40, 0.45, 0.50, 0.60]
db_grid = []
for eps in eps_grid:
    lbl = DBSCAN(eps=eps, min_samples=10).fit_predict(Z_eval)
    if len(set(lbl) - {-1}) >= 2:
        db_grid.append(cluster_metrics(Z_eval, lbl, f"DBSCAN (eps={eps}, MinPts=10)"))
    else:
        db_grid.append(
            dict(
                algorithm=f"DBSCAN (eps={eps}, MinPts=10)",
                n_clusters=len(set(lbl) - {-1}),
                noise_pct=float((lbl == -1).mean() * 100),
            )
        )
best_db = max([d for d in db_grid if "silhouette" in d], key=lambda d: d["silhouette"])
comparison.append(dict(best_db, fit_on=EVAL_ON))
for row in comparison:
    print(row)
# Kiểm tra ổn định K-Means: 10 seed khác nhau
stability_ari = [
    adjusted_rand_score(
        labels[eval_idx], KMeans(K, n_init=1, random_state=s).fit(Z).labels_[eval_idx]
    )
    for s in range(10)
]

# ---------- 6. Giải mã cụm ----------
base["cluster_raw"] = labels
profile = base.groupby("cluster_raw").agg(
    n=("R", "size"),
    R_mean=("R", "mean"),
    R_med=("R", "median"),
    F_mean=("F", "mean"),
    F_med=("F", "median"),
    M_mean=("M", "mean"),
    M_med=("M", "median"),
    C_mean=("C", "mean"),
    V_mean=("V", "mean"),
    multich=("n_channels", lambda s: (s >= 2).mean()),
    **{f"sh_{c}": (f"share_{c}", "mean") for c in CHANNELS},
)
profile["share_customers"] = profile.n / profile.n.sum() * 100
profile["share_revenue"] = base.groupby("cluster_raw").M.sum() / base.M.sum() * 100
profile["AOV"] = (
    base.groupby("cluster_raw").M.sum() / base.groupby("cluster_raw").F.sum()
)
centroids_z = pd.DataFrame(kmeans.cluster_centers_, columns=["R", "F", "M", "C", "V"])
# gán nhãn nghiệp vụ theo luật dựa trên tâm cụm
names = {}
remaining = set(profile.index)


def pick(score):
    idx = max(remaining, key=score)
    remaining.discard(idx)
    return idx


names[pick(lambda i: centroids_z.loc[i, "M"] + centroids_z.loc[i, "C"])] = "C1"
names[pick(lambda i: centroids_z.loc[i, "R"])] = "C5"
names[pick(lambda i: centroids_z.loc[i, "V"] - centroids_z.loc[i, "C"])] = "C2"
names[pick(lambda i: profile.loc[i, "sh_POS"])] = "C3"
names[remaining.pop()] = "C4"
base["cluster"] = base.cluster_raw.map(names)
profile.index = profile.index.map(names)
profile = profile.sort_index()
centroids_z.index = centroids_z.index.map(names)
centroids_z = centroids_z.sort_index()
# đối chiếu với nhóm hành vi tiềm ẩn (chỉ có được nhờ dữ liệu mô phỏng)
persons = pd.read_parquet(f"{TRUTH_DIR}/persons.parquet")
records = pd.read_parquet(f"{SILVER_DIR}/customer_source_clean.parquet")
truth = pd.read_parquet(f"{TRUTH_DIR}/records_truth.parquet")[
    ["record_id", "channel", "person_id"]
]
records = records.merge(
    truth, left_on=["src_id", "channel"], right_on=["record_id", "channel"]
)
gid_seg = (
    records.groupby("golden_id")
    .person_id.agg(lambda s: s.mode().iat[0])
    .map(persons.set_index("person_id").segment_true)
)
base["segment_true"] = gid_seg.reindex(base.index).values
ari = adjusted_rand_score(base.segment_true, base.cluster)
# ARI riêng cho khách có từ 3 đơn hoàn tất: hành vi quan sát đủ dài để phản ánh nhóm
# tiềm ẩn hơn so với khách chỉ có 1-2 đơn
f3 = base.F >= 3
ari_f3 = adjusted_rand_score(base.segment_true[f3], base.cluster[f3])
n_f3 = int(f3.sum())
crosstab = (
    pd.crosstab(base.cluster, base.segment_true, normalize="index").round(3) * 100
)

# ---------- 7. Đối chứng: phân cụm trên dữ liệu CHƯA hợp nhất ----------
# (mỗi tài khoản nguồn được xem là một "khách")
valid["acct"] = valid.channel + "_" + valid.record_id.astype(str)
by_account = valid.groupby("acct")
acc_feat = pd.DataFrame(
    dict(
        R=(REF_DATE - by_account.order_date.max()).dt.days,
        F=by_account.size(),
        M=by_account.net.sum(),
        V=by_account.voucher_used.mean(),
    )
)
acc_feat = acc_feat[(acc_feat.R <= 720) & (acc_feat.M > 0)]
X_acc = acc_feat.copy()
for col in ["R", "F", "M"]:
    X_acc[col] = np.log1p(X_acc[col])
Z_acc = StandardScaler().fit_transform(X_acc)
kmeans_acc = KMeans(K, n_init=10, random_state=SEED).fit(Z_acc)
acc_feat["cl"] = kmeans_acc.labels_
top_cluster = acc_feat.groupby("cl").M.mean().idxmax()
unmerged = dict(
    n_customers=len(acc_feat),
    top_cluster_share_cust=float((acc_feat.cl == top_cluster).mean() * 100),
    top_cluster_share_rev=float(
        acc_feat[acc_feat.cl == top_cluster].M.sum() / acc_feat.M.sum() * 100
    ),
    top_cluster_M_mean=float(acc_feat[acc_feat.cl == top_cluster].M.mean()),
    top_cluster_F_mean=float(acc_feat[acc_feat.cl == top_cluster].F.mean()),
)
# Khách đa kênh giá trị cao bị "chia nhỏ": bao nhiêu khách C1 (sau hợp nhất) có ít
# nhất một tài khoản KHÔNG nằm trong cụm giá trị cao khi chưa hợp nhất
golden_of_acc = valid.drop_duplicates("acct").set_index("acct").golden_id
acc_feat["golden_id"] = golden_of_acc.reindex(acc_feat.index).values
c1_ids = set(base.index[base.cluster == "C1"])
c1_acc = acc_feat[acc_feat.golden_id.isin(c1_ids)]
unmerged["C1_accounts"] = len(c1_acc)
unmerged["C1_accounts_in_top_cluster_pct"] = float(
    (c1_acc.cl == top_cluster).mean() * 100
)
unmerged["C1_customers_fully_recognized_pct"] = float(
    c1_acc.groupby("golden_id").cl.apply(lambda s: (s == top_cluster).all()).mean()
    * 100
)

base.to_parquet(f"{GOLD_DIR}/customer_segment.parquet")
out = dict(
    order_stats=order_stats,
    n_golden=n_all,
    n_buyers=n_buy,
    exclusions=exclusions,
    N=len(base),
    desc_raw=desc_raw.round(3).to_dict(),
    skew_raw=skew_raw.round(3).to_dict(),
    skew_log=skew_log.round(3).to_dict(),
    scaler_mean=dict(zip("RFMCV", scaler.mean_.round(4))),
    scaler_std=dict(zip("RFMCV", np.sqrt(scaler.var_).round(4))),
    k_selection=k_results.round(4).to_dict("records"),
    comparison=comparison,
    dbscan_grid=db_grid,
    kmeans_stability_ARI=dict(
        mean=float(np.mean(stability_ari)), min=float(np.min(stability_ari))
    ),
    profile=profile.round(4)
    .reset_index()
    .rename(columns={"cluster_raw": "cluster"})
    .to_dict("records"),
    centroids_z=centroids_z.round(3).reset_index().to_dict("records"),
    ARI_vs_latent=float(ari),
    ARI_vs_latent_F3=dict(ari=float(ari_f3), n=n_f3),
    crosstab_latent=crosstab.to_dict(),
    unmerged=unmerged,
    total_revenue_base=float(base.M.sum()),
    runtime_s=round(time.time() - t_start),
)
json.dump(
    out,
    open(f"{DATA}/clustering_results.json", "w"),
    indent=1,
    ensure_ascii=False,
    default=float,
)
np.save(f"{GOLD_DIR}/Z_sample.npy", Z_eval)
np.save(f"{GOLD_DIR}/sample_idx.npy", eval_idx)
np.save(f"{GOLD_DIR}/kdist.npy", k_dist)
X.to_parquet(f"{GOLD_DIR}/X_log.parquet")
print(profile.round(3).T)
print(centroids_z)
print("ARI", ari, "stab", np.mean(stability_ari))
print(unmerged)
print(crosstab)
