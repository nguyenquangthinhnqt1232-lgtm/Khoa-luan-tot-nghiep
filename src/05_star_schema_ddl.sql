-- =====================================================================
-- 05_star_schema_ddl.sql - Cơ sở dữ liệu hợp nhất KAIRO Gear (PostgreSQL 15+)
-- Schema silver: vùng dữ liệu tác nghiệp chuẩn hóa (3NF) - định danh khách hàng
-- Schema gold  : kho dữ liệu phân tích theo lược đồ hình sao (Kimball)
-- =====================================================================
CREATE EXTENSION IF NOT EXISTS pgcrypto;                        -- mã hóa cột, HMAC
CREATE SCHEMA IF NOT EXISTS silver;
CREATE SCHEMA IF NOT EXISTS gold;

-- ------------------------- SILVER (ERD) -------------------------------
CREATE TABLE silver.source_system (
    source_code      VARCHAR(10)  PRIMARY KEY,              -- POS, FANPAGE, SHOPEE, TIKTOK
    source_name      VARCHAR(100) NOT NULL,
    source_type      VARCHAR(30)  NOT NULL CHECK (source_type IN ('OFFLINE','OWNED_ONLINE','MARKETPLACE','SOCIAL_COMMERCE')),
    phone_masked     BOOLEAN      NOT NULL DEFAULT FALSE,     -- nguồn có che SĐT hay không
    extract_method   VARCHAR(30)  NOT NULL                    -- DB_QUERY, API, FILE_EXPORT
);

CREATE TABLE silver.golden_customer (
    golden_id        BIGINT       PRIMARY KEY,
    full_name        VARCHAR(150),
    phone_enc        BYTEA,                                    -- SĐT mã hóa đối xứng (pgp_sym_encrypt)
    email_enc        BYTEA,
    phone_hmac       CHAR(64),                                 -- HMAC-SHA256 có khóa bí mật: khóa đối sánh
    email_hmac       CHAR(64),
    province_code    VARCHAR(10),
    address_std      VARCHAR(300),
    n_source_records SMALLINT     NOT NULL DEFAULT 1,
    n_channels       SMALLINT     NOT NULL DEFAULT 1,
    member_type      VARCHAR(10)  NOT NULL DEFAULT 'N/A',
    created_at       TIMESTAMP    NOT NULL DEFAULT now(),
    updated_at       TIMESTAMP    NOT NULL DEFAULT now()
);

CREATE TABLE silver.source_customer (
    source_customer_id BIGSERIAL  PRIMARY KEY,
    source_code      VARCHAR(10)  NOT NULL REFERENCES silver.source_system(source_code),
    source_key       VARCHAR(64)  NOT NULL,                    -- mã KH tại nguồn (mã thẻ, mã KH Fanpage, buyer_username, buyer_id)
    name_raw         VARCHAR(200),
    name_norm        VARCHAR(200),                             -- NFC, bỏ dấu, viết thường, bỏ danh xưng
    surname_phonetic VARCHAR(20),
    given_phonetic   VARCHAR(20),
    phone_enc        BYTEA,                                    -- SĐT đầy đủ đã mã hóa; NULL nếu thiếu/bị che
    phone_hmac       CHAR(64),                                 -- khóa phân khối B4 (HMAC, không dò ngược được)
    phone_last2      CHAR(2),
    email_enc        BYTEA,
    email_hmac       CHAR(64),                                 -- khóa phân khối B5
    address_norm     VARCHAR(300),
    house_main       VARCHAR(10),
    street_key       VARCHAR(10),
    province_code    VARCHAR(10),
    loaded_at        TIMESTAMP    NOT NULL DEFAULT now(),
    UNIQUE (source_code, source_key)
);

CREATE TABLE silver.consent (                                   -- căn cứ xử lý dữ liệu cá nhân (Luật BVDLCN 2025)
    consent_id       BIGSERIAL    PRIMARY KEY,
    source_customer_id BIGINT     NOT NULL REFERENCES silver.source_customer(source_customer_id),
    purpose          VARCHAR(50)  NOT NULL CHECK (purpose IN ('GIAO_DICH','PHAN_TICH','TIEP_THI')),
    granted          BOOLEAN      NOT NULL,
    granted_at       TIMESTAMP    NOT NULL,
    withdrawn_at     TIMESTAMP
);
CREATE INDEX ix_consent_src ON silver.consent(source_customer_id, purpose);

CREATE TABLE silver.match_pair (                                -- kết quả so khớp từng cặp ứng viên
    pair_id          BIGSERIAL    PRIMARY KEY,
    source_customer_a BIGINT      NOT NULL REFERENCES silver.source_customer(source_customer_id),
    source_customer_b BIGINT      NOT NULL REFERENCES silver.source_customer(source_customer_id),
    gamma_vector     VARCHAR(60)  NOT NULL,                     -- ví dụ 'name=3;addr=2;phone=2;email=-1;prov=1'
    weight_w         NUMERIC(8,3) NOT NULL,
    score_s          NUMERIC(7,6) NOT NULL CHECK (score_s BETWEEN 0 AND 1),
    decision         VARCHAR(10)  NOT NULL CHECK (decision IN ('MATCH','REVIEW','NONMATCH')),
    run_id           INTEGER      NOT NULL,
    CHECK (source_customer_a < source_customer_b)
);

CREATE TABLE silver.review_task (                               -- hàng đợi duyệt thủ công (clerical review)
    review_id        BIGSERIAL    PRIMARY KEY,
    pair_id          BIGINT       NOT NULL UNIQUE REFERENCES silver.match_pair(pair_id),
    assigned_to      VARCHAR(50),
    reviewer_decision VARCHAR(10) CHECK (reviewer_decision IN ('MATCH','NONMATCH')),
    reviewed_at      TIMESTAMP
);

CREATE TABLE silver.identity_map (                              -- bản đồ định danh: bản ghi nguồn -> Golden Record
    source_customer_id BIGINT     PRIMARY KEY REFERENCES silver.source_customer(source_customer_id),
    golden_id        BIGINT       NOT NULL REFERENCES silver.golden_customer(golden_id),
    match_method     VARCHAR(10)  NOT NULL CHECK (match_method IN ('SEED','AUTO','REVIEW')),
    valid_from       TIMESTAMP    NOT NULL DEFAULT now()
);
CREATE INDEX ix_identity_golden ON silver.identity_map(golden_id);

CREATE TABLE silver.sales_order (
    order_id         BIGINT       PRIMARY KEY,
    source_code      VARCHAR(10)  NOT NULL REFERENCES silver.source_system(source_code),
    source_customer_id BIGINT     NOT NULL REFERENCES silver.source_customer(source_customer_id),
    order_ts         TIMESTAMP    NOT NULL,
    gross_amount     NUMERIC(14,0) NOT NULL CHECK (gross_amount >= 0),
    discount_amount  NUMERIC(14,0) NOT NULL DEFAULT 0,
    return_amount    NUMERIC(14,0) NOT NULL DEFAULT 0,
    voucher_used     BOOLEAN      NOT NULL DEFAULT FALSE,
    status           VARCHAR(10)  NOT NULL CHECK (status IN ('COMPLETED','CANCELLED','RETURNED'))
);

CREATE TABLE silver.audit_log (                                 -- nhật ký truy cập và thay đổi dữ liệu cá nhân
    log_id           BIGSERIAL    PRIMARY KEY,
    event_ts         TIMESTAMP    NOT NULL DEFAULT now(),
    db_user          VARCHAR(63)  NOT NULL DEFAULT current_user,
    action           VARCHAR(20)  NOT NULL,                    -- INSERT, UPDATE, DELETE, EXPORT
    object_name      VARCHAR(80)  NOT NULL,
    row_count        INTEGER,
    detail           JSONB
);
CREATE FUNCTION silver.fn_audit() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO silver.audit_log(action, object_name, row_count, detail)
    VALUES (TG_OP, TG_TABLE_SCHEMA || '.' || TG_TABLE_NAME, 1,
            jsonb_build_object('new', to_jsonb(NEW), 'old', to_jsonb(OLD)));
    RETURN NULL;
END $$;
CREATE TRIGGER trg_audit_identity AFTER INSERT OR UPDATE OR DELETE ON silver.identity_map
    FOR EACH ROW EXECUTE FUNCTION silver.fn_audit();
CREATE TRIGGER trg_audit_review AFTER UPDATE ON silver.review_task
    FOR EACH ROW EXECUTE FUNCTION silver.fn_audit();
-- --------------------------- GOLD (Star Schema) -----------------------
CREATE TABLE gold.dim_date (
    date_key         INTEGER      PRIMARY KEY,                  -- yyyymmdd
    full_date        DATE         NOT NULL UNIQUE,
    day_of_month     SMALLINT     NOT NULL,
    month_num        SMALLINT     NOT NULL,
    quarter_num      SMALLINT     NOT NULL,
    year_num         SMALLINT     NOT NULL,
    day_of_week      SMALLINT     NOT NULL,
    is_weekend       BOOLEAN      NOT NULL,
    is_mega_sale     BOOLEAN      NOT NULL                      -- ngày "đôi" 9/9, 10/10, 11/11, 12/12...
);

CREATE TABLE gold.dim_customer (                                -- SCD loại 2 cho tỉnh/thành và phân khúc
    customer_key     SERIAL       PRIMARY KEY,
    golden_id        BIGINT       NOT NULL,
    full_name        VARCHAR(150),
    province_code    VARCHAR(10),
    n_channels       SMALLINT,
    channel_set      VARCHAR(40),
    member_type      VARCHAR(10),
    segment_code     VARCHAR(5),                                -- C1..C5
    segment_name     VARCHAR(60),
    valid_from       DATE         NOT NULL,
    valid_to         DATE         NOT NULL DEFAULT DATE '9999-12-31',
    is_current       BOOLEAN      NOT NULL DEFAULT TRUE
);
CREATE INDEX ix_dimcust_golden ON gold.dim_customer(golden_id, is_current);

CREATE TABLE gold.dim_channel (
    channel_key      SMALLINT     PRIMARY KEY,
    channel_code     VARCHAR(10)  NOT NULL,
    channel_name     VARCHAR(60)  NOT NULL,
    channel_group    VARCHAR(30)  NOT NULL,                     -- OFFLINE / OWNED_ONLINE / MARKETPLACE / SOCIAL_COMMERCE
    point_of_sale    VARCHAR(80),                               -- tên cửa hàng hoặc gian hàng
    province_code    VARCHAR(10)
);

CREATE TABLE gold.dim_product (
    product_key      INTEGER      PRIMARY KEY,                  -- -1 = "Không xác định"
    sku              VARCHAR(30)  NOT NULL,
    product_name     VARCHAR(200) NOT NULL,
    category         VARCHAR(50),
    brand_line       VARCHAR(50),
    list_price       NUMERIC(12,0)
);

CREATE TABLE gold.dim_promotion (
    promotion_key    INTEGER      PRIMARY KEY,                  -- 0 = "Không khuyến mãi"
    promo_code       VARCHAR(40)  NOT NULL,
    promo_type       VARCHAR(30)  NOT NULL,                     -- NONE, VOUCHER_SHOP, VOUCHER_SAN, FLASH_SALE, LIVESTREAM
    funded_by        VARCHAR(20)  NOT NULL                      -- NHA_BAN, SAN, DONG_TAI_TRO
);

CREATE TABLE gold.fact_sales (                                  -- grain: một dòng sản phẩm trong một đơn hàng
    sales_key        BIGSERIAL    PRIMARY KEY,
    order_id         BIGINT       NOT NULL,                     -- degenerate dimension
    date_key         INTEGER      NOT NULL REFERENCES gold.dim_date(date_key),
    customer_key     INTEGER      NOT NULL REFERENCES gold.dim_customer(customer_key),
    channel_key      SMALLINT     NOT NULL REFERENCES gold.dim_channel(channel_key),
    product_key      INTEGER      NOT NULL REFERENCES gold.dim_product(product_key),
    promotion_key    INTEGER      NOT NULL REFERENCES gold.dim_promotion(promotion_key),
    order_status     VARCHAR(10)  NOT NULL,
    quantity         INTEGER      NOT NULL DEFAULT 1,
    gross_amount     NUMERIC(14,0) NOT NULL,
    discount_amount  NUMERIC(14,0) NOT NULL DEFAULT 0,
    return_amount    NUMERIC(14,0) NOT NULL DEFAULT 0,
    net_amount       NUMERIC(14,0) GENERATED ALWAYS AS (gross_amount - discount_amount - return_amount) STORED
);
CREATE INDEX ix_fact_sales_cust ON gold.fact_sales(customer_key, date_key);

CREATE TABLE gold.fact_customer_snapshot (                      -- periodic snapshot: RFM-CV theo kỳ chạy mô hình
    snapshot_date_key INTEGER     NOT NULL REFERENCES gold.dim_date(date_key),
    customer_key     INTEGER      NOT NULL REFERENCES gold.dim_customer(customer_key),
    recency_days     INTEGER      NOT NULL,
    frequency        INTEGER      NOT NULL,
    monetary         NUMERIC(14,0) NOT NULL,
    channel_entropy  NUMERIC(5,4) NOT NULL CHECK (channel_entropy BETWEEN 0 AND 1),
    voucher_ratio    NUMERIC(5,4) NOT NULL CHECK (voucher_ratio BETWEEN 0 AND 1),
    segment_code     VARCHAR(5)   NOT NULL,
    PRIMARY KEY (snapshot_date_key, customer_key)
);

-- Truy vấn mẫu: doanh thu thuần theo phân khúc x nhóm kênh, 6 tháng gần nhất
-- SELECT c.segment_name, ch.channel_group, SUM(f.net_amount) AS revenue
-- FROM gold.fact_sales f
-- JOIN gold.dim_customer c ON c.customer_key = f.customer_key
-- JOIN gold.dim_channel ch ON ch.channel_key = f.channel_key
-- JOIN gold.dim_date d ON d.date_key = f.date_key
-- WHERE f.order_status = 'COMPLETED' AND d.full_date > DATE '2025-12-31'
-- GROUP BY 1, 2 ORDER BY 1, 3 DESC;

-- ------------------------ PHÂN QUYỀN VÀ BẢO MẬT ------------------------
-- Bốn vai trò theo nguyên tắc đặc quyền tối thiểu; tài khoản người dùng là thành viên
CREATE ROLE kairo_etl NOLOGIN;          -- dịch vụ ETL: ghi silver, gold
CREATE ROLE kairo_analyst NOLOGIN;      -- phân tích: chỉ đọc gold, không thấy dữ liệu định danh
CREATE ROLE kairo_marketing NOLOGIN;    -- tiếp thị: chỉ lấy tệp đối tượng qua hàm có ghi nhật ký
CREATE ROLE kairo_reviewer NOLOGIN;     -- duyệt cặp: chỉ thấy nhiệm vụ được giao cho mình
REVOKE ALL ON SCHEMA silver, gold FROM PUBLIC;
GRANT USAGE ON SCHEMA silver, gold TO kairo_etl;
GRANT ALL ON ALL TABLES IN SCHEMA silver, gold TO kairo_etl;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA silver, gold TO kairo_etl;
GRANT USAGE ON SCHEMA gold TO kairo_analyst, kairo_marketing;
GRANT SELECT ON ALL TABLES IN SCHEMA gold TO kairo_analyst;
GRANT USAGE ON SCHEMA silver TO kairo_reviewer;
GRANT SELECT, UPDATE (reviewer_decision, reviewed_at) ON silver.review_task TO kairo_reviewer;
-- Bảo mật mức dòng: người duyệt chỉ đọc, sửa nhiệm vụ của chính mình
ALTER TABLE silver.review_task ENABLE ROW LEVEL SECURITY;
CREATE POLICY p_review_own ON silver.review_task
    FOR ALL TO kairo_reviewer USING (assigned_to = current_user);
CREATE POLICY p_review_etl ON silver.review_task FOR ALL TO kairo_etl USING (true);
-- Xuất tệp đối tượng: chỉ khách còn hiệu lực đồng ý TIEP_THI; SĐT, email được băm
-- SHA-256 theo yêu cầu đối sánh của nền tảng quảng cáo ngay lúc xuất; mỗi lần gọi
-- đều ghi vào audit_log. Khóa giải mã do dịch vụ xuất nạp vào biến phiên kairo.enc_key.
CREATE FUNCTION gold.fn_export_audience(p_campaign TEXT, p_golden_ids BIGINT[])
RETURNS TABLE (golden_id BIGINT, phone_sha256 TEXT, email_sha256 TEXT)
LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog, public AS $$
DECLARE n INTEGER;
BEGIN
    RETURN QUERY
    SELECT g.golden_id,
           encode(digest(pgp_sym_decrypt(g.phone_enc, current_setting('kairo.enc_key')), 'sha256'), 'hex'),
           encode(digest(pgp_sym_decrypt(g.email_enc, current_setting('kairo.enc_key')), 'sha256'), 'hex')
    FROM silver.golden_customer g
    WHERE g.golden_id = ANY (p_golden_ids)
      AND EXISTS (SELECT 1 FROM silver.identity_map m
                  JOIN silver.consent c ON c.source_customer_id = m.source_customer_id
                  WHERE m.golden_id = g.golden_id AND c.purpose = 'TIEP_THI'
                    AND c.granted AND c.withdrawn_at IS NULL);
    GET DIAGNOSTICS n = ROW_COUNT;
    INSERT INTO silver.audit_log(db_user, action, object_name, row_count, detail)
    VALUES (coalesce(nullif(current_setting('role'), 'none'), session_user),
            'EXPORT', 'gold.fn_export_audience', n,
            jsonb_build_object('campaign', p_campaign, 'requested', cardinality(p_golden_ids)));
END $$;
REVOKE ALL ON FUNCTION gold.fn_export_audience(TEXT, BIGINT[]) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION gold.fn_export_audience(TEXT, BIGINT[]) TO kairo_marketing;
