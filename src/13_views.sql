-- =====================================================================
-- 13_views.sql - Các VIEW minh họa trên CSDL hợp nhất KAIRO Gear
-- Ngày chốt dữ liệu: 30/06/2026. Mọi VIEW chỉ đọc, không chứa SĐT/email.
-- =====================================================================

-- (1) RFM-CV tính trực tiếp bằng SQL từ đơn hàng hoàn tất của mọi kênh
CREATE OR REPLACE VIEW gold.v_customer_rfmcv AS
WITH o AS (
    SELECT m.golden_id, s.source_code, s.order_ts::date AS order_date,
           s.gross_amount - s.discount_amount - s.return_amount AS net,
           s.voucher_used
    FROM silver.sales_order s
    JOIN silver.identity_map m USING (source_customer_id)
    WHERE s.status = 'COMPLETED'
),
agg AS (
    SELECT golden_id,
           DATE '2026-06-30' - max(order_date) AS recency_days,
           count(*)                            AS frequency,
           sum(net)                            AS monetary,
           avg(voucher_used::int)              AS voucher_ratio,
           sum(net) FILTER (WHERE source_code = 'POS')     AS net_pos,
           sum(net) FILTER (WHERE source_code = 'FANPAGE') AS net_fanpage,
           sum(net) FILTER (WHERE source_code = 'SHOPEE')  AS net_shopee,
           sum(net) FILTER (WHERE source_code = 'TIKTOK')  AS net_tiktok
    FROM o GROUP BY golden_id
),
share AS (
    SELECT golden_id, source_code,
           greatest(sum(net) / nullif(sum(sum(net)) OVER (PARTITION BY golden_id), 0), 0) AS p
    FROM o GROUP BY golden_id, source_code
),
ent AS (
    SELECT golden_id,
           least(greatest(-sum(CASE WHEN p > 0 THEN p * ln(p) ELSE 0 END) / ln(4), 0), 1)
               AS channel_entropy,
           count(*) FILTER (WHERE p > 0) AS n_channels
    FROM share GROUP BY golden_id
)
SELECT a.golden_id, a.recency_days, a.frequency, a.monetary, e.channel_entropy,
       a.voucher_ratio, e.n_channels,
       coalesce(a.net_pos, 0) / nullif(a.monetary, 0) AS share_pos,
       coalesce(a.net_fanpage, 0) / nullif(a.monetary, 0) AS share_fanpage,
       coalesce(a.net_shopee, 0) / nullif(a.monetary, 0) AS share_shopee,
       coalesce(a.net_tiktok, 0) / nullif(a.monetary, 0) AS share_tiktok
FROM agg a JOIN ent e USING (golden_id);

-- (2) Tập phân tích: loại khách sỉ, khách ngừng mua quá 720 ngày, M <= 0 (Mục 3.5.1)
CREATE OR REPLACE VIEW gold.v_analysis_base AS
SELECT r.*
FROM gold.v_customer_rfmcv r
JOIN silver.golden_customer g USING (golden_id)
WHERE g.member_type <> 'SI' AND r.recency_days <= 720 AND r.monetary > 0;

-- (3) Golden Record còn hiệu lực đồng ý nhận tiếp thị (ít nhất một bản ghi nguồn)
CREATE OR REPLACE VIEW gold.v_golden_consent AS
SELECT m.golden_id, bool_or(c.granted AND c.withdrawn_at IS NULL) AS marketing_ok
FROM silver.identity_map m
JOIN silver.consent c ON c.source_customer_id = m.source_customer_id
WHERE c.purpose = 'TIEP_THI'
GROUP BY m.golden_id;

-- (4) Tệp đối tượng của bảy kịch bản K1-K7 (Bảng 4.3), kèm cờ đồng ý
CREATE OR REPLACE VIEW gold.v_campaign_audience AS
WITH seg AS (
    SELECT dc.golden_id, f.segment_code, b.recency_days, b.n_channels, b.share_pos
    FROM gold.fact_customer_snapshot f
    JOIN gold.dim_customer dc ON dc.customer_key = f.customer_key AND dc.is_current
    JOIN gold.v_analysis_base b ON b.golden_id = dc.golden_id
)
SELECT k.campaign, s.golden_id, s.segment_code,
       coalesce(gc.marketing_ok, false) AS marketing_ok
FROM seg s
CROSS JOIN LATERAL (VALUES
    ('K1', s.segment_code = 'C1'),
    ('K2', s.segment_code = 'C3' AND s.n_channels = 1),
    ('K3', s.segment_code = 'C3' AND s.share_pos > 0.5),
    ('K4', s.segment_code = 'C4'),
    ('K5', s.segment_code = 'C2'),
    ('K6', s.segment_code = 'C5' AND s.recency_days <= 180),
    ('K7', s.recency_days > 180)
) AS k(campaign, is_member)
LEFT JOIN gold.v_golden_consent gc ON gc.golden_id = s.golden_id
WHERE k.is_member;

-- (5) "Rời bỏ giả": tài khoản ngừng mua > 180 ngày tại kênh của nó nhưng chính khách đó
--     vẫn mua ở kênh khác trong 90 ngày gần nhất (khách thuộc tập phân tích)
CREATE OR REPLACE VIEW gold.v_pseudo_churn AS
WITH acc AS (
    SELECT s.source_customer_id, s.source_code, m.golden_id,
           max(s.order_ts)::date AS last_order_account
    FROM silver.sales_order s
    JOIN silver.identity_map m USING (source_customer_id)
    JOIN gold.v_analysis_base b ON b.golden_id = m.golden_id
    WHERE s.status = 'COMPLETED'
    GROUP BY s.source_customer_id, s.source_code, m.golden_id
),
g AS (SELECT golden_id, max(last_order_account) AS last_order_any FROM acc GROUP BY golden_id)
SELECT acc.*, g.last_order_any,
       DATE '2026-06-30' - acc.last_order_account > 180 AS churn_by_account,
       DATE '2026-06-30' - acc.last_order_account > 180
           AND DATE '2026-06-30' - g.last_order_any <= 90 AS pseudo_churn
FROM acc JOIN g USING (golden_id);

-- (6) Doanh thu thuần theo phân khúc x kênh (dữ liệu cho Dashboard chiến lược)
CREATE OR REPLACE VIEW gold.v_segment_channel_revenue AS
SELECT dc.segment_code, ch.channel_code,
       count(DISTINCT dc.golden_id) AS customers,
       sum(fs.net_amount)           AS net_revenue
FROM gold.fact_sales fs
JOIN gold.dim_customer dc ON dc.customer_key = fs.customer_key AND dc.is_current
JOIN gold.dim_channel ch ON ch.channel_key = fs.channel_key
JOIN gold.v_analysis_base b ON b.golden_id = dc.golden_id
WHERE fs.order_status = 'COMPLETED'
GROUP BY dc.segment_code, ch.channel_code;

-- (7) Thẻ KPI: mỗi thẻ ghi rõ tổng thể được tính
CREATE OR REPLACE VIEW gold.v_kpi AS
SELECT 'golden_records' AS kpi, 'Toàn bộ Golden Record' AS population,
       count(*)::numeric AS value FROM silver.golden_customer
UNION ALL
SELECT 'multichannel_share', 'Toàn bộ Golden Record',
       round(100.0 * avg((n_channels >= 2)::int), 1) FROM silver.golden_customer
UNION ALL
SELECT 'analysis_customers', 'Tập phân tích', count(*) FROM gold.v_analysis_base
UNION ALL
SELECT 'analysis_net_revenue_bn', 'Tập phân tích',
       round(sum(monetary) / 1e9, 2) FROM gold.v_analysis_base
UNION ALL
SELECT 'analysis_multichannel_share', 'Tập phân tích',
       round(100.0 * avg((n_channels >= 2)::int), 1) FROM gold.v_analysis_base
UNION ALL
SELECT 'due_45_60', 'Tập phân tích',
       count(*) FROM gold.v_analysis_base WHERE recency_days BETWEEN 45 AND 60
UNION ALL
SELECT 'risk_121_180', 'Tập phân tích',
       count(*) FROM gold.v_analysis_base WHERE recency_days BETWEEN 121 AND 180
UNION ALL
SELECT 'pseudo_churn_accounts', 'Tài khoản thuộc tập phân tích',
       count(*) FILTER (WHERE pseudo_churn) FROM gold.v_pseudo_churn
UNION ALL
SELECT 'review_queue', 'Cặp chờ duyệt (silver.review_task)',
       count(*) FROM silver.review_task;

GRANT SELECT ON ALL TABLES IN SCHEMA gold TO kairo_analyst;
