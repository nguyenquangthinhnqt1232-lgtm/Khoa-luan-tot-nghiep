"""
07_robustness.py
Kiểm định độ vững của kết quả trên tập dữ liệu chính (D1):
 (1) độ nhạy của ngưỡng gộp tự động θ_U;  (2) mô phỏng người duyệt có sai sót;
 (3) chất lượng dữ liệu khách hàng trước/sau hợp nhất;
 (4) kiểm định Kruskal–Wallis giữa các cụm.
Kết quả lưu tại data/robustness_d1.json
"""

import ast
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import kruskal

DATA = os.environ.get("DATA_ROOT", "./data")
records = pd.read_parquet(f"{DATA}/silver/customer_source_clean.parquet")
truth = pd.read_parquet(f"{DATA}/ground_truth/records_truth.parquet")[
    ["record_id", "channel", "person_id"]
]
records = (
    records.merge(
        truth,
        left_on=["src_id", "channel"],
        right_on=["record_id", "channel"],
        how="left",
    )
    .sort_values("rid")
    .reset_index(drop=True)
)
person_of = records.person_id.values
n_records = len(records)
cand = pd.read_parquet(f"{DATA}/silver/candidate_pairs.parquet")
true_pairs = int(
    (records.groupby("person_id").size().pipe(lambda s: s * (s - 1) // 2)).sum()
)
# luật "bằng chứng định danh mạnh" đã được tính và lưu ở bước 02
strong = cand.strong.values


def clusters(mask):
    src, dst = cand.rid_x.values[mask], cand.rid_y.values[mask]
    graph = coo_matrix((np.ones(len(src)), (src, dst)), shape=(n_records, n_records))
    return connected_components(graph, directed=False)[1]


def evaluate(labels):
    pair_df = pd.DataFrame(dict(c=labels, p=person_of))
    pred_pairs = int(
        (pair_df.groupby("c").size().pipe(lambda s: s * (s - 1) // 2)).sum()
    )
    tp = int(
        (pair_df.groupby(["c", "p"]).size().pipe(lambda s: s * (s - 1) // 2)).sum()
    )
    precision = tp / pred_pairs if pred_pairs else 1.0
    recall = tp / true_pairs
    return dict(
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(2 * precision * recall / (precision + recall), 4),
        profiles=int(pair_df.c.nunique()),
        fp_pairs=pred_pairs - tp,
    )


out = {}
# (1) độ nhạy ngưỡng θ_U (chỉ gộp tự động)
posterior = cand.S.values
sweep = []
for theta in [0.50, 0.62, 0.70, 0.80, 0.86, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999]:
    row = evaluate(clusters((posterior >= theta) & strong))
    row["theta_U"] = theta
    sweep.append(row)
    print(row)
out["threshold_sweep"] = sweep

# (2) người duyệt có sai sót trên các cặp thuộc vùng REVIEW
auto = (cand.decision == "MATCH").values
review = (cand.decision == "REVIEW").values
is_match = cand.is_match.values
rng = np.random.default_rng(11)
rev_res = []
for error_rate in [0.0, 0.05, 0.10, 0.20]:
    flip = rng.random(len(cand)) < error_rate
    reviewer_says_match = np.where(flip, ~is_match, is_match)
    row = evaluate(clusters(auto | (review & reviewer_says_match)))
    row["reviewer_error"] = error_rate
    rev_res.append(row)
    print(row)
out["reviewer_error"] = rev_res

# (3) chất lượng dữ liệu trước / sau hợp nhất
golden = pd.read_parquet(f"{DATA}/silver/golden_record.parquet")


def pct(x):
    return round(float(np.mean(x)) * 100, 1)


before = dict(
    phone_full=pct(records.phone_full != ""),
    email=pct(records.email_n != ""),
    address=pct(records.address != ""),
    direct_contact=pct((records.phone_full != "") | (records.email_n != "")),
)
after = dict(
    phone_full=pct(golden.phone != ""),
    email=pct(golden.email != ""),
    address=pct(golden.address != ""),
    direct_contact=pct((golden.phone != "") | (golden.email != "")),
)
platform_cust = golden[golden.channels.str.contains("SHOPEE|TIKTOK")]
platform_recs = records[records.channel.isin(["SHOPEE", "TIKTOK"])]
platform = dict(
    platform_records=len(platform_recs),
    platform_records_direct=pct(
        (platform_recs.phone_full != "") | (platform_recs.email_n != "")
    ),
    platform_customers=len(platform_cust),
    platform_customers_direct=pct(
        (platform_cust.phone != "") | (platform_cust.email != "")
    ),
    platform_customers_direct_n=int(
        ((platform_cust.phone != "") | (platform_cust.email != "")).sum()
    ),
)
uniqueness = dict(
    records=n_records,
    persons=int(records.person_id.nunique()),
    golden=len(golden),
    uniqueness_before=round(records.person_id.nunique() / n_records * 100, 1),
    uniqueness_after=round(records.person_id.nunique() / len(golden) * 100, 1),
)


# số dạng ghi SĐT và tên tỉnh/thành trên các trường có cấu trúc
def phone_pattern(raw):
    if not raw:
        return None
    return re.sub(r"\d", "9", raw)


raw = pd.concat(
    [
        pd.read_csv(
            f"{DATA}/bronze/pos_khach_hang.csv", dtype=str, keep_default_na=False
        ).rename(columns={"sdt": "phone"}),
        pd.read_csv(
            f"{DATA}/bronze/fanpage_khach_hang.csv", dtype=str, keep_default_na=False
        ).rename(columns={"sdt": "phone"}),
    ]
)
phone_patterns = (
    raw.phone.map(phone_pattern).dropna().map(lambda p: re.sub(r"9+", "9", p)).nunique()
)
# Số cách ghi tên tỉnh/thành: phần sau dấu phẩy cuối của địa chỉ
# (bốn kênh, trước chuẩn hóa)
addr_all = pd.concat(
    [
        pd.read_csv(f"{DATA}/bronze/{f}.csv", dtype=str, keep_default_na=False)[c]
        for f, c in [
            ("pos_khach_hang", "dia_chi"),
            ("fanpage_khach_hang", "dia_chi"),
            ("shopee_buyers", "shipping_address"),
            ("tiktok_buyers", "delivery_address"),
        ]
    ]
)


def strip_accents_lower(text):
    text = (
        unicodedata.normalize("NFD", unicodedata.normalize("NFC", text))
        .replace("đ", "d")
        .replace("Đ", "D")
    )
    return "".join(char for char in text if unicodedata.category(char) != "Mn").lower()


# Dùng chung từ điển tỉnh/thành của bước ETL: đọc phép gán PROV_MAP trong mã 02
# bằng cây cú pháp (không chạy mã đó)
_etl_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "02_etl_entity_resolution.py"
)
_etl_tree = ast.parse(open(_etl_path, encoding="utf-8").read())
PROV_MAP = next(
    ast.literal_eval(node.value)
    for node in _etl_tree.body
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "PROV_MAP"
)
last_seg = addr_all[addr_all.str.contains(",")].str.split(",").str[-1].str.strip()
# không tính các biến thể do lỗi chính tả
is_known = last_seg.map(lambda x: strip_accents_lower(x) in PROV_MAP)
prov_variants = last_seg[is_known].nunique()
consistency = dict(
    phone_patterns_before=int(phone_patterns),
    province_variants_before=int(prov_variants),
    province_codes_after=int(records.prov_block[records.prov_block != ""].nunique()),
)
out["data_quality"] = dict(
    before=before,
    after=after,
    platform=platform,
    uniqueness=uniqueness,
    consistency=consistency,
)
print(out["data_quality"])

# (4) Kruskal–Wallis cho 5 biến giữa 5 cụm
segments = pd.read_parquet(f"{DATA}/gold/customer_segment.parquet")
kruskal_res = {}
for var in ["R", "F", "M", "C", "V"]:
    groups = [group[var].values for _, group in segments.groupby("cluster")]
    h_stat, p_value = kruskal(*groups)
    kruskal_res[var] = dict(
        H=round(float(h_stat), 1),
        p=float(p_value),
        eps2=round(float(h_stat / (len(segments) - 1)), 3),
    )
out["kruskal"] = kruskal_res
print(kruskal_res)

# (4b) Kiểm định trên các biến KHÔNG tham gia phân cụm (tránh lập luận vòng)
from scipy.stats import chi2_contingency  # noqa: E402

CHANNELS = ["POS", "FANPAGE", "SHOPEE", "TIKTOK"]
identity_map = pd.read_parquet(f"{DATA}/silver/identity_map.parquet")
golden_of = dict(
    zip(zip(identity_map.channel, identity_map.src_id), identity_map.golden_id)
)
orders = []
for channel in CHANNELS:
    frame = pd.read_csv(
        f"{DATA}/bronze/{channel.lower()}_orders.csv", parse_dates=["order_date"]
    )
    frame["channel"] = channel
    orders.append(frame)
orders = pd.concat(orders, ignore_index=True)
orders["golden_id"] = [
    golden_of[(c, r)] for c, r in zip(orders.channel, orders.record_id)
]
orders = orders[orders.golden_id.isin(segments.index)]
completed = orders[orders.status == "COMPLETED"]


def median_gap(dates):
    days = np.sort(dates.values.astype("datetime64[D]").astype(int))
    return float(np.median(np.diff(days))) if len(days) >= 2 else np.nan


external = pd.DataFrame(
    dict(
        aov_gross=completed.groupby("golden_id").gross_amount.mean(),
        return_rate=orders.groupby("golden_id").apply(
            lambda d: ((d.status == "RETURNED") | (d.return_amount > 0)).mean()
        ),
        cancel_rate=orders.groupby("golden_id").apply(
            lambda d: (d.status == "CANCELLED").mean()
        ),
        gap_days=completed.groupby("golden_id").order_date.apply(median_gap),
    )
).reindex(segments.index)
external["cluster"] = segments.cluster
external_res = {}
for var in ["aov_gross", "return_rate", "cancel_rate", "gap_days"]:
    sub = external[[var, "cluster"]].dropna()
    groups = [g[var].values for _, g in sub.groupby("cluster")]
    h_stat, p_value = kruskal(*groups)
    external_res[var] = dict(
        n=int(len(sub)),
        H=round(float(h_stat), 1),
        p=float(p_value),
        eps2=round(float(h_stat / (len(sub) - 1)), 4),
        median_by_cluster={
            str(k): round(float(v), 4)
            for k, v in sub.groupby("cluster")[var].median().items()
        },
        mean_by_cluster={
            str(k): round(float(v), 4)
            for k, v in sub.groupby("cluster")[var].mean().items()
        },
    )
golden_prov = pd.read_parquet(f"{DATA}/silver/golden_record.parquet").province
# chỉ xét khách có tỉnh/thành đọc được từ địa chỉ thật (bỏ nhóm thiếu địa chỉ)
known_prov = golden_prov.reindex(segments.index)
known_prov = known_prov[known_prov != ""]
prov_tab = pd.crosstab(
    segments.cluster.reindex(known_prov.index),
    known_prov.map(lambda p: "HCM" if p == "HCM" else "KHAC"),
)
chi2, p_chi, dof, _ = chi2_contingency(prov_tab)
n_tab = prov_tab.values.sum()
external_res["province"] = dict(
    chi2=round(float(chi2), 1),
    p=float(p_chi),
    dof=int(dof),
    cramers_v=round(float(np.sqrt(chi2 / (n_tab * (min(prov_tab.shape) - 1)))), 4),
    table=prov_tab.to_dict(),
)
out["kruskal_external"] = external_res
print(external_res)

# (5) đối chiếu cụm với nhóm hành vi tiềm ẩn của bộ sinh dữ liệu (phần thảo luận)
crosstab = pd.crosstab(segments.cluster, segments.segment_true)
out["latent_purity"] = (crosstab.max(1) / crosstab.sum(1)).round(3).to_dict()
out["latent_crosstab"] = crosstab.to_dict()
json.dump(
    out,
    open(f"{DATA}/robustness_d1.json", "w"),
    indent=1,
    ensure_ascii=False,
    default=float,
)
print(out["latent_purity"])
