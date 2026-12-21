"""
12_load_postgres.py
Nạp kết quả của chuỗi xử lý (tầng silver, gold dạng Parquet) vào CSDL PostgreSQL đã tạo
bằng 05_star_schema_ddl.sql, rồi tạo các VIEW ở 13_views.sql.

Biến môi trường:
  PGDSN      chuỗi kết nối, mặc định "host=/tmp port=5433 dbname=kairo user=postgres"
  ENC_KEY    khóa mã hóa cột (pgp_sym_encrypt) - chỉ dịch vụ ETL biết
  HMAC_KEY   khóa bí mật của HMAC-SHA256 dùng làm khóa đối sánh
Hai khóa chỉ được truyền qua biến phiên của PostgreSQL, không lưu trong bảng nào.
"""

import io
import os

import numpy as np
import pandas as pd
import psycopg2

DATA = os.environ.get("DATA_ROOT", "./data")
DSN = os.environ.get("PGDSN", "host=/tmp port=5433 dbname=kairo user=postgres")
ENC_KEY = os.environ.get("ENC_KEY", "demo-enc-key-chi-dung-cho-thuc-nghiem")
HMAC_KEY = os.environ.get("HMAC_KEY", "demo-hmac-key-chi-dung-cho-thuc-nghiem")
REF_DATE = pd.Timestamp("2026-06-30")
CHANNELS = ["POS", "FANPAGE", "SHOPEE", "TIKTOK"]

conn = psycopg2.connect(DSN)
cur = conn.cursor()
cur.execute("SELECT set_config('kairo.enc_key', %s, false)", (ENC_KEY,))
cur.execute("SELECT set_config('kairo.hmac_key', %s, false)", (HMAC_KEY,))


def copy_frame(frame, table, columns):
    """Nạp DataFrame vào bảng bằng COPY (giá trị rỗng -> NULL)."""
    buffer = io.StringIO()
    frame[columns].to_csv(buffer, index=False, header=False, na_rep="\\N")
    buffer.seek(0)
    cur.copy_expert(
        f"COPY {table} ({', '.join(columns)}) FROM STDIN WITH (FORMAT csv, NULL '\\N')",
        buffer,
    )


def blank_to_none(series):
    return series.where(series.astype(str) != "", None)


# ---------- silver.source_system ----------
cur.execute("""INSERT INTO silver.source_system VALUES
    ('POS', 'Phần mềm bán hàng tại 3 cửa hàng', 'OFFLINE', false, 'DB_QUERY'),
    ('FANPAGE', 'Facebook Fanpage và Zalo OA', 'OWNED_ONLINE', false, 'FILE_EXPORT'),
    ('SHOPEE', 'Gian hàng Shopee', 'MARKETPLACE', true, 'FILE_EXPORT'),
    ('TIKTOK', 'Gian hàng TikTok Shop', 'SOCIAL_COMMERCE', true, 'FILE_EXPORT')""")

# ---------- silver.source_customer (mã hóa SĐT, email; khóa đối sánh HMAC) ----------
records = pd.read_parquet(f"{DATA}/silver/customer_source_clean.parquet")
records["source_customer_id"] = records.rid + 1
stage = pd.DataFrame(
    dict(
        source_customer_id=records.source_customer_id,
        source_code=records.channel,
        source_key=records.src_id.astype(str),
        name_raw=records.name,
        name_norm=blank_to_none(records.name_n),
        surname_phonetic=blank_to_none(records.sur_ph),
        given_phonetic=blank_to_none(records.given_ph),
        phone_plain=blank_to_none(records.phone_full),
        phone_last2=blank_to_none(records.phone_last2),
        email_plain=blank_to_none(records.email_n),
        address_norm=blank_to_none(records.addr_n),
        house_main=blank_to_none(records.house_main),
        street_key=blank_to_none(records.street_key),
        province_code=blank_to_none(records.prov_match),
    )
)
cur.execute(
    "CREATE TEMP TABLE stage_sc (source_customer_id BIGINT, source_code TEXT, "
    "source_key TEXT, name_raw TEXT, name_norm TEXT, surname_phonetic TEXT, "
    "given_phonetic TEXT, phone_plain TEXT, phone_last2 TEXT, email_plain TEXT, "
    "address_norm TEXT, house_main TEXT, street_key TEXT, province_code TEXT)"
)
copy_frame(stage, "stage_sc", list(stage.columns))
cur.execute(
    """INSERT INTO silver.source_customer (source_customer_id, source_code, source_key,
        name_raw, name_norm, surname_phonetic, given_phonetic, phone_enc, phone_hmac,
        phone_last2, email_enc, email_hmac, address_norm, house_main, street_key,
        province_code)
    SELECT source_customer_id, source_code, source_key, name_raw, name_norm,
        surname_phonetic, given_phonetic,
        pgp_sym_encrypt(phone_plain, current_setting('kairo.enc_key')),
        encode(hmac(phone_plain, current_setting('kairo.hmac_key'), 'sha256'), 'hex'),
        phone_last2,
        pgp_sym_encrypt(email_plain, current_setting('kairo.enc_key')),
        encode(hmac(email_plain, current_setting('kairo.hmac_key'), 'sha256'), 'hex'),
        address_norm, house_main, street_key, province_code
    FROM stage_sc"""
)
cur.execute("DROP TABLE stage_sc")  # bản rõ chỉ tồn tại trong bảng tạm của phiên
cur.execute(
    "SELECT setval('silver.source_customer_source_customer_id_seq', "
    "(SELECT max(source_customer_id) FROM silver.source_customer))"
)

# ---------- silver.golden_customer ----------
golden = pd.read_parquet(f"{DATA}/silver/golden_record.parquet").reset_index()
gstage = pd.DataFrame(
    dict(
        golden_id=golden.golden_id,
        full_name=golden.full_name,
        phone_plain=blank_to_none(golden.phone),
        email_plain=blank_to_none(golden.email),
        province_code=blank_to_none(golden.province),
        address_std=blank_to_none(golden.address),
        n_source_records=golden.n_source_records,
        n_channels=golden.n_channels,
        member_type=golden.member_type,
    )
)
cur.execute(
    "CREATE TEMP TABLE stage_g (golden_id BIGINT, full_name TEXT, phone_plain TEXT, "
    "email_plain TEXT, province_code TEXT, address_std TEXT, n_source_records INT, "
    "n_channels INT, member_type TEXT)"
)
copy_frame(gstage, "stage_g", list(gstage.columns))
cur.execute(
    """INSERT INTO silver.golden_customer (golden_id, full_name, phone_enc, email_enc,
        phone_hmac, email_hmac, province_code, address_std, n_source_records,
        n_channels, member_type)
    SELECT golden_id, full_name,
        pgp_sym_encrypt(phone_plain, current_setting('kairo.enc_key')),
        pgp_sym_encrypt(email_plain, current_setting('kairo.enc_key')),
        encode(hmac(phone_plain, current_setting('kairo.hmac_key'), 'sha256'), 'hex'),
        encode(hmac(email_plain, current_setting('kairo.hmac_key'), 'sha256'), 'hex'),
        province_code, address_std, n_source_records, n_channels, member_type
    FROM stage_g"""
)
cur.execute("DROP TABLE stage_g")

# ---------- silver.match_pair, review_task ----------
pairs = pd.read_parquet(f"{DATA}/silver/candidate_pairs.parquet")
gamma_cols = ["f_name", "f_addr", "f_phone", "f_email", "f_prov"]  # biến của mô hình FS
pairs["gamma_vector"] = [
    ";".join(f"{c[2:]}={v}" for c, v in zip(gamma_cols, row))
    for row in pairs[gamma_cols].itertuples(index=False)
]
pairs["pair_id"] = np.arange(1, len(pairs) + 1)
pairs["source_customer_a"] = pairs.rid_x + 1
pairs["source_customer_b"] = pairs.rid_y + 1
pairs["weight_w"] = pairs.W.round(3)
pairs["score_s"] = pairs.S.round(6)
pairs["run_id"] = 1
copy_frame(
    pairs,
    "silver.match_pair",
    [
        "pair_id",
        "source_customer_a",
        "source_customer_b",
        "gamma_vector",
        "weight_w",
        "score_s",
        "decision",
        "run_id",
    ],
)
review = pairs[pairs.decision == "REVIEW"].copy()
review["review_id"] = np.arange(1, len(review) + 1)
review["assigned_to"] = np.where(
    review.review_id % 2 == 0, "nv_duyet_01", "nv_duyet_02"
)
# Mô phỏng người duyệt quyết định đúng (như Mục 3.4.2)
review["reviewer_decision"] = np.where(review.is_match, "MATCH", "NONMATCH")
review["reviewed_at"] = "2026-06-30 20:00:00"
copy_frame(
    review,
    "silver.review_task",
    ["review_id", "pair_id", "assigned_to", "reviewer_decision", "reviewed_at"],
)

# ---------- silver.identity_map (tắt trigger khi nạp lần đầu, ghi một dòng LOAD) ----------
identity = pd.read_parquet(f"{DATA}/silver/identity_map.parquet")
identity["source_customer_id"] = identity.rid + 1
size = identity.groupby("golden_id").rid.transform("size")
first = ~identity.duplicated("golden_id")
reviewed_rids = set(review.rid_x[review.is_match]) | set(review.rid_y[review.is_match])
identity["match_method"] = np.where(
    first | (size == 1),
    "SEED",
    np.where(identity.rid.isin(reviewed_rids), "REVIEW", "AUTO"),
)
cur.execute("ALTER TABLE silver.identity_map DISABLE TRIGGER trg_audit_identity")
copy_frame(
    identity, "silver.identity_map", ["source_customer_id", "golden_id", "match_method"]
)
cur.execute("ALTER TABLE silver.identity_map ENABLE TRIGGER trg_audit_identity")
cur.execute(
    "INSERT INTO silver.audit_log(action, object_name, row_count, detail) "
    "VALUES ('LOAD', 'silver.identity_map', %s, '{\"run_id\": 1}')",
    (len(identity),),
)

# ---------- silver.consent ----------
consent = pd.read_parquet(f"{DATA}/silver/consent.parquet")
consent = consent[consent.granted].copy()
consent["source_customer_id"] = consent.rid + 1
consent["granted_at"] = "2025-01-01 00:00:00"
consent["withdrawn_at"] = np.where(consent.withdrawn, "2026-03-01 00:00:00", None)
copy_frame(
    consent,
    "silver.consent",
    ["source_customer_id", "purpose", "granted", "granted_at", "withdrawn_at"],
)

# ---------- silver.sales_order ----------
src_lookup = dict(zip(zip(records.channel, records.src_id), records.source_customer_id))
orders = []
for channel in CHANNELS:
    frame = pd.read_csv(f"{DATA}/bronze/{channel.lower()}_orders.csv")
    frame["source_code"] = channel
    orders.append(frame)
orders = pd.concat(orders, ignore_index=True)
orders["source_customer_id"] = [
    src_lookup[(c, r)] for c, r in zip(orders.source_code, orders.record_id)
]
orders["order_ts"] = orders.order_date
copy_frame(
    orders,
    "silver.sales_order",
    [
        "order_id",
        "source_code",
        "source_customer_id",
        "order_ts",
        "gross_amount",
        "discount_amount",
        "return_amount",
        "voucher_used",
        "status",
    ],
)

# ---------- gold: bảng chiều ----------
days = pd.date_range("2024-01-01", "2026-12-31")
mega = (days.month == days.day) | ((days.month == 12) & (days.day == 12))
dim_date = pd.DataFrame(
    dict(
        date_key=days.strftime("%Y%m%d").astype(int),
        full_date=days.date,
        day_of_month=days.day,
        month_num=days.month,
        quarter_num=days.quarter,
        year_num=days.year,
        day_of_week=days.dayofweek + 1,
        is_weekend=days.dayofweek >= 5,
        is_mega_sale=mega,
    )
)
copy_frame(dim_date, "gold.dim_date", list(dim_date.columns))
cur.execute("""INSERT INTO gold.dim_channel VALUES
    (1, 'POS', 'Cửa hàng', 'OFFLINE', '3 cửa hàng KAIRO Gear', 'HCM'),
    (2, 'FANPAGE', 'Fanpage/Zalo OA', 'OWNED_ONLINE', 'KAIRO Gear Fanpage', NULL),
    (3, 'SHOPEE', 'Shopee', 'MARKETPLACE', 'KAIRO Gear Official', NULL),
    (4, 'TIKTOK', 'TikTok Shop', 'SOCIAL_COMMERCE', 'KAIRO Gear Shop', NULL)""")
cur.execute(
    "INSERT INTO gold.dim_product VALUES (-1, 'N/A', 'Không xác định (dữ liệu "
    "chưa có dòng hàng)', NULL, NULL, NULL)"
)
cur.execute("""INSERT INTO gold.dim_promotion VALUES (0, 'NONE', 'NONE', 'NHA_BAN'),
    (1, 'VOUCHER', 'VOUCHER_SHOP', 'NHA_BAN')""")
segments = pd.read_parquet(f"{DATA}/gold/customer_segment.parquet")
SEGMENT_NAMES = {
    "C1": "Tín đồ đa kênh",
    "C2": "Thợ săn ưu đãi trên sàn",
    "C3": "Khách trung thành đơn kênh",
    "C4": "Khách khám phá đa kênh",
    "C5": "Khách mua thưa, giá gốc",
}
dim_customer = golden[
    ["golden_id", "full_name", "province", "n_channels", "channels", "member_type"]
].copy()
dim_customer["customer_key"] = np.arange(1, len(dim_customer) + 1)
dim_customer["province_code"] = blank_to_none(dim_customer.province)
dim_customer["channel_set"] = dim_customer.channels
dim_customer["segment_code"] = dim_customer.golden_id.map(segments.cluster)
dim_customer["segment_name"] = dim_customer.segment_code.map(SEGMENT_NAMES)
dim_customer["valid_from"] = REF_DATE.date()
copy_frame(
    dim_customer,
    "gold.dim_customer",
    [
        "customer_key",
        "golden_id",
        "full_name",
        "province_code",
        "n_channels",
        "channel_set",
        "member_type",
        "segment_code",
        "segment_name",
        "valid_from",
    ],
)
cur.execute(
    "SELECT setval('gold.dim_customer_customer_key_seq', (SELECT max(customer_key) "
    "FROM gold.dim_customer))"
)

# ---------- gold: bảng sự kiện ----------
golden_of = dict(zip(identity.source_customer_id, identity.golden_id))
key_of = dict(zip(dim_customer.golden_id, dim_customer.customer_key))
orders["customer_key"] = orders.source_customer_id.map(golden_of).map(key_of)
orders["date_key"] = pd.to_datetime(orders.order_date).dt.strftime("%Y%m%d").astype(int)
orders["channel_key"] = orders.source_code.map(
    {c: i + 1 for i, c in enumerate(CHANNELS)}
)
orders["product_key"] = -1
orders["promotion_key"] = orders.voucher_used.astype(int)
orders["order_status"] = orders.status
copy_frame(
    orders,
    "gold.fact_sales",
    [
        "order_id",
        "date_key",
        "customer_key",
        "channel_key",
        "product_key",
        "promotion_key",
        "order_status",
        "gross_amount",
        "discount_amount",
        "return_amount",
    ],
)
snapshot = segments.reset_index().rename(columns={"index": "golden_id"})
snapshot["customer_key"] = snapshot.golden_id.map(key_of)
snapshot["snapshot_date_key"] = int(REF_DATE.strftime("%Y%m%d"))
snapshot = snapshot.rename(
    columns=dict(
        R="recency_days",
        F="frequency",
        M="monetary",
        C="channel_entropy",
        V="voucher_ratio",
        cluster="segment_code",
    )
)
snapshot["channel_entropy"] = snapshot.channel_entropy.round(4)
snapshot["voucher_ratio"] = snapshot.voucher_ratio.round(4)
copy_frame(
    snapshot,
    "gold.fact_customer_snapshot",
    [
        "snapshot_date_key",
        "customer_key",
        "recency_days",
        "frequency",
        "monetary",
        "channel_entropy",
        "voucher_ratio",
        "segment_code",
    ],
)
conn.commit()

# ---------- VIEW ----------
views_sql = open(
    os.path.join(os.path.dirname(__file__), "13_views.sql"), encoding="utf-8"
)
cur.execute(views_sql.read())
conn.commit()
cur.execute("ANALYZE")
conn.commit()
for table in [
    "silver.source_customer",
    "silver.golden_customer",
    "silver.identity_map",
    "silver.match_pair",
    "silver.review_task",
    "silver.consent",
    "silver.sales_order",
    "gold.dim_customer",
    "gold.fact_sales",
    "gold.fact_customer_snapshot",
    "silver.audit_log",
]:
    cur.execute(f"SELECT count(*) FROM {table}")
    print(f"{table:32s} {cur.fetchone()[0]:>8,}")
conn.close()
