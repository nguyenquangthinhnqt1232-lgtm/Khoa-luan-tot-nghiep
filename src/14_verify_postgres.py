"""
14_verify_postgres.py
Đối chiếu kết quả tính bằng SQL trên PostgreSQL với kết quả tính bằng Python, và kiểm tra
phân quyền (GRANT/REVOKE, bảo mật mức dòng, nhật ký xuất dữ liệu).
Kết quả: data/postgres_checks.json
"""

import json
import os
import time

import numpy as np
import pandas as pd
import psycopg2

DATA = os.environ.get("DATA_ROOT", "./data")
DSN = os.environ.get("PGDSN", "host=/tmp port=5433 dbname=kairo user=postgres")
ENC_KEY = os.environ.get("ENC_KEY", "demo-enc-key-chi-dung-cho-thuc-nghiem")
conn = psycopg2.connect(DSN)
conn.autocommit = True
cur = conn.cursor()
out = {}


def query(sql, params=None):
    cur.execute(sql, params)
    return cur.fetchall()


def timed(sql):
    start = time.perf_counter()
    cur.execute(sql)
    rows = cur.fetchall()
    return rows, round((time.perf_counter() - start) * 1000, 1)


cur.execute("SELECT version()")
out["server"] = cur.fetchone()[0].split(" on ")[0]

# (1) RFM-CV bằng SQL so với Python
sql_base = (
    pd.DataFrame(
        query(
            "SELECT golden_id, recency_days, frequency, monetary, channel_entropy, "
            "voucher_ratio FROM gold.v_analysis_base"
        ),
        columns=["golden_id", "R", "F", "M", "C", "V"],
    )
    .set_index("golden_id")
    .astype(float)
)
py_base = pd.read_parquet(f"{DATA}/gold/customer_segment.parquet")[
    ["R", "F", "M", "C", "V"]
]
joined = py_base.join(sql_base, rsuffix="_sql", how="outer")
out["rfmcv_match"] = dict(
    python_rows=int(len(py_base)),
    sql_rows=int(len(sql_base)),
    same_customers=bool(set(py_base.index) == set(sql_base.index)),
    **{
        f"max_abs_diff_{v}": float(np.abs(joined[v] - joined[f"{v}_sql"]).max())
        for v in ["R", "F", "M", "C", "V"]
    },
)

# (2) Quy mô K1-K7 bằng SQL so với Python (ch4_stats, consent_stats)
ch4 = json.load(open(f"{DATA}/ch4_stats.json"))
consent = json.load(open(f"{DATA}/consent_stats.json"))
rows = query(
    "SELECT campaign, count(*), count(*) FILTER (WHERE marketing_ok) "
    "FROM gold.v_campaign_audience GROUP BY campaign ORDER BY campaign"
)
out["audiences"] = {
    k: dict(
        sql_total=n,
        sql_consent=nc,
        python_total=ch4["sizes"][k],
        python_consent=consent["audiences"][k]["with_consent"],
    )
    for k, n, nc in rows
}

# (3) Rời bỏ giả theo tài khoản
n_churn, n_false, n_gid = query(
    "SELECT count(*) FILTER (WHERE churn_by_account), count(*) FILTER (WHERE pseudo_churn), "
    "count(DISTINCT golden_id) FILTER (WHERE pseudo_churn) FROM gold.v_pseudo_churn"
)[0]
out["pseudo_churn"] = dict(
    sql=[n_churn, n_false, n_gid],
    python=[
        ch4["acct_churn"]["n"],
        ch4["acct_churn"]["false"],
        ch4["acct_churn"]["false_gid"],
    ],
)

# (4) Thẻ KPI và thời gian truy vấn
kpi_rows, kpi_ms = timed("SELECT kpi, population, value FROM gold.v_kpi")
out["kpi"] = {k: dict(population=p, value=float(v)) for k, p, v in kpi_rows}
_, matrix_ms = timed("SELECT * FROM gold.v_segment_channel_revenue")
_, audience_ms = timed(
    "SELECT campaign, count(*) FROM gold.v_campaign_audience GROUP BY 1"
)
out["query_ms"] = dict(kpi=kpi_ms, segment_channel=matrix_ms, audiences=audience_ms)

# (5) Phân quyền: tạo tài khoản thử thuộc từng vai trò
for user, role in [
    ("an_phan_tich", "kairo_analyst"),
    ("mai_tiep_thi", "kairo_marketing"),
    ("nv_duyet_01", "kairo_reviewer"),
]:
    cur.execute(f"DROP ROLE IF EXISTS {user}")
    cur.execute(f"CREATE ROLE {user} LOGIN IN ROLE {role}")
security = {}
cur.execute("SET ROLE an_phan_tich")
for table in ["silver.source_customer", "silver.golden_customer", "gold.v_kpi"]:
    try:
        cur.execute(f"SELECT count(*) FROM {table}")
        security[f"analyst_select_{table}"] = f"cho phép ({cur.fetchone()[0]:,} dòng)"
    except psycopg2.Error as err:
        security[f"analyst_select_{table}"] = (
            "bị từ chối: " + err.pgerror.split("\n")[0]
        )
cur.execute("RESET ROLE")
cur.execute("SET ROLE nv_duyet_01")
security["reviewer_visible_tasks"] = query("SELECT count(*) FROM silver.review_task")[
    0
][0]
security["total_tasks"] = None
cur.execute("RESET ROLE")
security["total_tasks"] = query("SELECT count(*) FROM silver.review_task")[0][0]
k1_ids = [
    r[0]
    for r in query(
        "SELECT golden_id FROM gold.v_campaign_audience WHERE campaign = 'K1'"
    )
]
cur.execute("SET ROLE mai_tiep_thi")
try:
    cur.execute("SELECT count(*) FROM silver.golden_customer")
    security["marketing_select_golden"] = "cho phép"
except psycopg2.Error as err:
    security["marketing_select_golden"] = "bị từ chối: " + err.pgerror.split("\n")[0]
cur.execute("SELECT set_config('kairo.enc_key', %s, false)", (ENC_KEY,))
exported = query(
    "SELECT count(*), count(phone_sha256) FROM gold.fn_export_audience(%s, %s)",
    ("K1", k1_ids),
)[0]
cur.execute("RESET ROLE")
security["marketing_export_K1"] = dict(
    requested=len(k1_ids), returned=exported[0], with_phone=exported[1]
)
security["audit_last"] = query(
    "SELECT action, object_name, row_count, db_user, detail::text FROM silver.audit_log "
    "ORDER BY log_id DESC LIMIT 1"
)[0]
plain = query(
    "SELECT count(*) FROM silver.source_customer WHERE phone_enc IS NOT NULL"
)[0][0]
security["phone_stored_encrypted_rows"] = plain
out["security"] = security
json.dump(
    out,
    open(f"{DATA}/postgres_checks.json", "w"),
    indent=1,
    ensure_ascii=False,
    default=str,
)
print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
