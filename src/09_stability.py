"""Kiểm định độ ổn định của nghiệm K-Means (K = 5) trên tập RFM-CV đã hợp nhất.
(a) Độ nhạy với khởi tạo: 10 hạt giống, n_init = 1  -> ARI so với nghiệm chính
(b) Cấu hình triển khai: 10 hạt giống, n_init = 10  -> ARI so với nghiệm chính
(c) Bootstrap: 20 mẫu lặp có hoàn lại, huấn luyện n_init = 10,
    gán toàn bộ khách hàng -> ARI
    và chỉ số Jaccard theo từng cụm (Hennig, 2007) để xem cụm nào bền vững.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

DATA = os.environ.get("DATA_ROOT", "./data")
X = pd.read_parquet(f"{DATA}/gold/X_log.parquet")
seg = pd.read_parquet(f"{DATA}/gold/customer_segment.parquet").loc[X.index]
Z = StandardScaler().fit_transform(X[["R", "F", "M", "C", "V"]].values)
main = KMeans(5, init="k-means++", n_init=10, random_state=42).fit(Z)
labels = main.labels_
# ánh xạ nhãn số -> tên phân khúc C1..C5 như trong luận văn
segment_name = seg.groupby("cluster_raw").cluster.first().to_dict()
assert (
    seg.cluster_raw.values == labels
).mean() > 0.999, "nghiệm chính không khớp tệp phân khúc"


def ari_seeds(n_init):
    return [
        adjusted_rand_score(
            labels, KMeans(5, n_init=n_init, random_state=seed).fit(Z).labels_
        )
        for seed in range(10)
    ]


ari_n1 = ari_seeds(1)
ari_n10 = ari_seeds(10)

rng = np.random.default_rng(7)
boot_ari, jaccard = [], {c: [] for c in range(5)}
for boot in range(20):
    boot_idx = rng.choice(len(Z), len(Z), replace=True)
    kmeans_boot = KMeans(5, n_init=10, random_state=boot).fit(Z[boot_idx])
    labels_boot = kmeans_boot.predict(Z)
    boot_ari.append(adjusted_rand_score(labels, labels_boot))
    for cl in range(5):  # Jaccard tốt nhất của cụm cl với một cụm bootstrap
        in_cluster = labels == cl
        jaccard[cl].append(
            max(
                (
                    (in_cluster & (labels_boot == other)).sum()
                    / (in_cluster | (labels_boot == other)).sum()
                )
                for other in range(5)
            )
        )

result = dict(
    init_n1=dict(
        mean=float(np.mean(ari_n1)),
        min=float(np.min(ari_n1)),
        max=float(np.max(ari_n1)),
    ),
    init_n10=dict(
        mean=float(np.mean(ari_n10)),
        min=float(np.min(ari_n10)),
        max=float(np.max(ari_n10)),
    ),
    bootstrap=dict(
        B=20,
        mean=float(np.mean(boot_ari)),
        min=float(np.min(boot_ari)),
        max=float(np.max(boot_ari)),
    ),
    jaccard={
        segment_name[cl]: dict(mean=float(np.mean(vals)), min=float(np.min(vals)))
        for cl, vals in jaccard.items()
    },
)
json.dump(result, open(f"{DATA}/stability.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(result, indent=1, ensure_ascii=False))
