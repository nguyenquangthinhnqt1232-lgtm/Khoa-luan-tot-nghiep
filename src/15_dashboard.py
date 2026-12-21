"""
15_dashboard.py
Dựng hai Dashboard nguyên mẫu (chiến lược và tác nghiệp) dưới dạng trang HTML độc lập.
Mọi con số được truy vấn trực tiếp từ các VIEW của schema gold trên PostgreSQL ngay lúc
chạy script (lịch chạy đề xuất: sau ETL 02:00 hằng đêm). Trang có chú giải khi rê chuột
và bộ lọc phân khúc; không cần thư viện ngoài.
Kết quả: dashboard/dashboard_chien_luoc.html, dashboard/dashboard_tac_nghiep.html
"""

import html
import json
import os
from datetime import datetime

import psycopg2

DSN = os.environ.get("PGDSN", "host=/tmp port=5433 dbname=kairo user=postgres")
OUT = os.environ.get("DASH_DIR", "./dashboard")
os.makedirs(OUT, exist_ok=True)
conn = psycopg2.connect(DSN)
cur = conn.cursor()


def rows(sql):
    cur.execute(sql)
    return cur.fetchall()


SEG = ["C1", "C2", "C3", "C4", "C5"]
SEG_NAME = {
    "C1": "Tín đồ đa kênh",
    "C2": "Thợ săn ưu đãi trên sàn",
    "C3": "Trung thành đơn kênh",
    "C4": "Khám phá đa kênh",
    "C5": "Mua thưa, giá gốc",
}
CH = ["POS", "FANPAGE", "SHOPEE", "TIKTOK"]
CH_NAME = {
    "POS": "Cửa hàng",
    "FANPAGE": "Fanpage",
    "SHOPEE": "Shopee",
    "TIKTOK": "TikTok Shop",
}
CH_COLOR = {
    "POS": "#2a78d6",
    "FANPAGE": "#eb6834",
    "SHOPEE": "#1baf7a",
    "TIKTOK": "#eda100",
}
INK, INK2, MUTED, LINE = "#1d1d1b", "#4a4945", "#7a7974", "#e3e2dc"


def vn(x, d=0):
    """Định dạng số kiểu Việt Nam: dấu chấm phân nghìn, dấu phẩy thập phân."""
    s = f"{x:,.{d}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


kpi = {
    k: (p, float(v))
    for k, p, v in rows("SELECT kpi, population, value FROM gold.v_kpi")
}
n_records = rows("SELECT count(*) FROM silver.source_customer")[0][0]
n_multi = rows("SELECT count(*) FROM silver.golden_customer WHERE n_channels >= 2")[0][
    0
]
pseudo_gid = rows(
    "SELECT count(DISTINCT golden_id) FROM gold.v_pseudo_churn WHERE pseudo_churn"
)[0][0]
mat = {
    (s, c): (int(n), float(r))
    for s, c, n, r in rows(
        "SELECT segment_code, channel_code, customers, net_revenue FROM gold.v_segment_channel_revenue"
    )
}
prof = {
    s: (int(n), float(m))
    for s, n, m in rows("""SELECT f.segment_code, count(*), sum(b.monetary)
       FROM gold.fact_customer_snapshot f
       JOIN gold.dim_customer dc ON dc.customer_key = f.customer_key
       JOIN gold.v_analysis_base b ON b.golden_id = dc.golden_id GROUP BY 1""")
}
n_all = sum(v[0] for v in prof.values())
m_all = sum(v[1] for v in prof.values())
monthly = rows(
    """SELECT to_char(d.full_date, 'YYYY-MM') AS ym, ch.channel_code, sum(fs.net_amount)
       FROM gold.fact_sales fs
       JOIN gold.dim_date d ON d.date_key = fs.date_key
       JOIN gold.dim_channel ch ON ch.channel_key = fs.channel_key
       JOIN gold.dim_customer dc ON dc.customer_key = fs.customer_key
       JOIN gold.v_analysis_base b ON b.golden_id = dc.golden_id
       WHERE fs.order_status = 'COMPLETED' GROUP BY 1, 2 ORDER BY 1"""
)
months = sorted({m for m, _, _ in monthly})
series = {c: [0.0] * len(months) for c in CH}
for m, c, v in monthly:
    series[c][months.index(m)] = float(v) / 1e9
action = {s: (int(a), int(b)) for s, a, b in rows("""SELECT f.segment_code,
              count(*) FILTER (WHERE b.recency_days BETWEEN 45 AND 60),
              count(*) FILTER (WHERE b.recency_days BETWEEN 121 AND 180)
       FROM gold.fact_customer_snapshot f
       JOIN gold.dim_customer dc ON dc.customer_key = f.customer_key
       JOIN gold.v_analysis_base b ON b.golden_id = dc.golden_id GROUP BY 1""")}
aud = {
    k: (int(n), int(c))
    for k, n, c in rows(
        "SELECT campaign, count(*), count(*) FILTER (WHERE marketing_ok) "
        "FROM gold.v_campaign_audience GROUP BY 1"
    )
}
aud_seg = {
    (k, s): int(n)
    for k, s, n in rows(
        "SELECT campaign, segment_code, count(*) FROM gold.v_campaign_audience GROUP BY 1, 2"
    )
}
review_by = rows(
    "SELECT assigned_to, count(*) FROM silver.review_task GROUP BY 1 ORDER BY 1"
)
stamp = datetime(2026, 7, 1, 2, 0).strftime("%d/%m/%Y %H:%M")
conn.close()

CSS = f"""
*{{box-sizing:border-box}}
body{{margin:0;background:#f6f5f1;color:{INK};font:14px/1.45 Inter,"DejaVu Sans",sans-serif}}
.wrap{{max-width:1360px;margin:0 auto;padding:22px 26px 26px}}
h1{{font-size:21px;margin:0 0 2px;font-weight:650;letter-spacing:-.01em}}
.meta{{color:{MUTED};font-size:12.5px;margin-bottom:16px}}
.grid{{display:grid;gap:14px}}
.kpis{{grid-template-columns:repeat(4,1fr);margin-bottom:14px}}
.card{{background:#fff;border:1px solid {LINE};border-radius:10px;padding:14px 16px}}
.kpi .lab{{color:{INK2};font-size:13px}}
.kpi .val{{font-size:28px;font-weight:680;margin:2px 0 4px;font-variant-numeric:tabular-nums}}
.kpi .pop{{color:{MUTED};font-size:12px;border-top:1px dashed {LINE};padding-top:6px}}
.kpi .pop b{{color:{INK2};font-weight:600}}
h2{{font-size:14.5px;margin:0 0 10px;font-weight:620}}
h2 small{{font-weight:400;color:{MUTED};font-size:12px;margin-left:6px}}
svg text{{font-family:Inter,"DejaVu Sans",sans-serif}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th{{text-align:left;color:{MUTED};font-weight:500;border-bottom:1px solid {LINE};padding:6px 8px}}
td{{border-bottom:1px solid #efeee9;padding:7px 8px;font-variant-numeric:tabular-nums}}
td.n{{text-align:right}}
.chips{{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}}
.chip{{border:1px solid {LINE};background:#fff;border-radius:16px;padding:3px 11px;font-size:12.5px;cursor:pointer}}
.chip[aria-pressed=true]{{background:{INK};color:#fff;border-color:{INK}}}
.chip:focus-visible{{outline:2px solid #2a78d6;outline-offset:2px}}
.legend{{display:flex;gap:14px;font-size:12px;color:{INK2};margin-top:4px}}
.sw{{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}}
.foot{{color:{MUTED};font-size:11.5px;margin-top:12px}}
#tip{{position:fixed;pointer-events:none;background:{INK};color:#fff;font-size:12px;padding:5px 8px;border-radius:5px;opacity:0;transition:opacity .1s}}
"""
TIP_JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>{tip.textContent=el.dataset.tip;tip.style.opacity=1;
  tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';});
 el.addEventListener('mouseleave',()=>tip.style.opacity=0);});
"""


def kpi_card(label, value, population, note=""):
    extra = f" · {html.escape(note)}" if note else ""
    return (
        f'<div class="card kpi"><div class="lab">{html.escape(label)}</div>'
        f'<div class="val">{value}</div><div class="pop">Tổng thể: '
        f"<b>{html.escape(population)}</b>{extra}</div></div>"
    )


def page(title, meta, body):
    return (
        f'<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>"
        f'<div class="wrap"><h1>{html.escape(title)}</h1><div class="meta">{meta}</div>'
        f'{body}</div><div id="tip"></div><script>{TIP_JS}</script></body></html>'
    )


# ======================= Dashboard chiến lược =======================
c13_rev = (prof["C1"][1] + prof["C3"][1]) / m_all * 100
c13_n = (prof["C1"][0] + prof["C3"][0]) / n_all * 100
kpis = "".join(
    [
        kpi_card(
            "Khách hàng hợp nhất",
            vn(kpi["golden_records"][1]),
            "toàn bộ Golden Record",
            f"{vn(n_records)} bản ghi nguồn",
        ),
        kpi_card(
            "Tỷ lệ khách đa kênh",
            vn(kpi["multichannel_share"][1], 1) + "%",
            "toàn bộ Golden Record",
            f"{vn(n_multi)} khách mua ≥ 2 kênh",
        ),
        kpi_card(
            "Doanh thu thuần 30 tháng",
            vn(kpi["analysis_net_revenue_bn"][1], 2) + " tỷ đồng",
            "tập phân tích",
            f"{vn(kpi['analysis_customers'][1])} khách, R ≤ 720 ngày",
        ),
        kpi_card(
            "C1 + C3: tỷ trọng doanh thu",
            vn(c13_rev, 1) + "%",
            "tập phân tích",
            f"chiếm {vn(c13_n, 1)}% số khách",
        ),
    ]
)
# Heatmap phân khúc x kênh (một sắc độ, đậm dần theo doanh thu)
vmax = max(v[1] for v in mat.values())
cw, ch_, x0, y0 = 112, 46, 214, 30
cells = []
for j, c in enumerate(CH):
    cells.append(
        f'<text x="{x0 + j * cw + cw / 2}" y="18" text-anchor="middle" '
        f'font-size="12.5" fill="{INK2}">{CH_NAME[c]}</text>'
    )
for i, s in enumerate(SEG):
    cells.append(
        f'<text x="{x0 - 10}" y="{y0 + i * ch_ + ch_ / 2 + 4}" text-anchor="end" '
        f'font-size="12.5" fill="{INK}">{s} · {SEG_NAME[s]}</text>'
    )
    for j, c in enumerate(CH):
        n, v = mat.get((s, c), (0, 0.0))
        t = v / vmax
        r_, g_, b_ = [
            int(a + (b - a) * t) for a, b in zip((232, 240, 251), (13, 54, 107))
        ]
        fg = "#fff" if t > 0.5 else INK
        tip = (
            f"{s} × {CH_NAME[c]}: {vn(v / 1e9, 2)} tỷ đồng, {vn(n)} khách có mua "
            f"tại kênh này"
        )
        cells.append(
            f'<g data-tip="{tip}"><rect x="{x0 + j * cw + 1}" y="{y0 + i * ch_ + 1}" '
            f'width="{cw - 2}" height="{ch_ - 2}" rx="4" fill="rgb({r_},{g_},{b_})"/>'
            f'<text x="{x0 + j * cw + cw / 2}" y="{y0 + i * ch_ + ch_ / 2 + 5}" '
            f'text-anchor="middle" font-size="13.5" font-weight="600" fill="{fg}">'
            f"{vn(v / 1e9, 2)}</text></g>"
        )
heat = (
    f'<svg viewBox="0 0 {x0 + 4 * cw + 4} {y0 + 5 * ch_ + 6}" width="100%">'
    + "".join(cells)
    + "</svg>"
)
# Cơ cấu phân khúc: % khách vs % doanh thu
bars = []
bw, by0, bh = 300, 8, 44
for i, s in enumerate(SEG):
    pc, pr = prof[s][0] / n_all * 100, prof[s][1] / m_all * 100
    y = by0 + i * bh
    bars.append(f'<text x="0" y="{y + 18}" font-size="12.5">{s}</text>')
    for k, (val, col, lab) in enumerate(
        [(pc, "#9aa3ad", "khách"), (pr, INK, "doanh thu")]
    ):
        yy = y + 4 + k * 17
        w = val / 45 * bw
        bars.append(
            f'<g data-tip="{s}: {vn(val, 1)}% {lab}"><rect x="34" y="{yy}" '
            f'width="{w:.1f}" height="13" rx="3" fill="{col}"/>'
            f'<text x="{34 + w + 6:.1f}" y="{yy + 11}" font-size="11.5" fill="{INK2}">'
            f"{vn(val, 1)}%</text></g>"
        )
mix = (
    f'<svg viewBox="0 0 400 {by0 + 5 * bh}" width="100%">' + "".join(bars) + "</svg>"
    f'<div class="legend"><span><i class="sw" style="background:#9aa3ad"></i>% số khách</span>'
    f'<span><i class="sw" style="background:{INK}"></i>% doanh thu thuần</span></div>'
)
# Doanh thu thuần theo tháng và kênh
W_, H_, L_, B_ = 860, 230, 46, 26
ymax = max(max(v) for v in series.values()) * 1.12
pts = []
for k in range(0, 31, 5):
    pass
grid = []
for t in range(0, int(ymax * 10) + 1, 1):
    val = t / 10
    if val > ymax or (t % 1):
        continue
for tick in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
    if tick > ymax:
        break
    yy = H_ - B_ - tick / ymax * (H_ - B_ - 10)
    grid.append(
        f'<line x1="{L_}" x2="{W_}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{LINE}"/>'
        f'<text x="{L_ - 6}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" '
        f'fill="{MUTED}">{vn(tick, 1)}</text>'
    )
step = (W_ - L_ - 70) / (len(months) - 1)
for i, m in enumerate(months):
    if m.endswith("-01") or m.endswith("-07"):
        grid.append(
            f'<text x="{L_ + i * step:.1f}" y="{H_ - 6}" text-anchor="middle" '
            f'font-size="11" fill="{MUTED}">{m[5:]}/{m[:4]}</text>'
        )
for c in CH:
    coords = [
        (L_ + i * step, H_ - B_ - v / ymax * (H_ - B_ - 10))
        for i, v in enumerate(series[c])
    ]
    path = " ".join(
        f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(coords)
    )
    pts.append(
        f'<path d="{path}" fill="none" stroke="{CH_COLOR[c]}" stroke-width="2"/>'
    )
    for (x, y), m, v in zip(coords, months, series[c]):
        pts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="transparent" '
            f'data-tip="{CH_NAME[c]} {m[5:]}/{m[:4]}: {vn(v, 3)} tỷ đồng"/>'
        )
    lx, ly = coords[-1]
    pts.append(
        f'<text x="{lx + 8:.1f}" y="{ly + 4:.1f}" font-size="11.5" '
        f'fill="{CH_COLOR[c]}" font-weight="600">{CH_NAME[c]}</text>'
    )
trend = f'<svg viewBox="0 0 {W_} {H_}" width="100%">' + "".join(grid + pts) + "</svg>"
body = (
    f'<div class="grid kpis">{kpis}</div>'
    f'<div class="grid" style="grid-template-columns:1.45fr 1fr">'
    f'<div class="card"><h2>Doanh thu thuần theo phân khúc × kênh<small>tỷ đồng, '
    f"01/2024–06/2026, tập phân tích</small></h2>{heat}</div>"
    f'<div class="card"><h2>Cơ cấu phân khúc<small>tập phân tích</small></h2>{mix}</div></div>'
    f'<div class="foot">Nguồn dữ liệu: PostgreSQL 16, CSDL kairo, schema gold '
    f"(VIEW gold.v_kpi, gold.v_segment_channel_revenue, gold.v_analysis_base). "
    f"Dữ liệu mô phỏng của đề tài.</div>"
)
meta = (
    f"Kỳ dữ liệu 01/01/2024–30/06/2026 · Làm mới sau ETL lúc {stamp} · "
    f"Người xem: vai trò kairo_analyst (chỉ đọc schema gold)"
)
open(f"{OUT}/dashboard_chien_luoc.html", "w", encoding="utf-8").write(
    page("KAIRO Gear · Dashboard chiến lược khách hàng hợp nhất", meta, body)
)

# ======================= Dashboard tác nghiệp =======================
kpis2 = "".join(
    [
        kpi_card(
            "Khách đến hạn mua lại",
            vn(kpi["due_45_60"][1]),
            "tập phân tích",
            "R từ 45 đến 60 ngày",
        ),
        kpi_card(
            "Khách có nguy cơ rời bỏ",
            vn(kpi["risk_121_180"][1]),
            "tập phân tích",
            "R từ 121 đến 180 ngày, tính trên mọi kênh",
        ),
        kpi_card(
            "Cảnh báo rời bỏ giả được chặn",
            vn(kpi["pseudo_churn_accounts"][1]),
            "tài khoản kênh",
            f"của {vn(pseudo_gid)} khách vẫn mua ≤ 90 ngày",
        ),
        kpi_card(
            "Hàng đợi duyệt định danh",
            vn(kpi["review_queue"][1]),
            "cặp hồ sơ REVIEW",
            " · ".join(f"{u}: {vn(n)}" for u, n in review_by),
        ),
    ]
)
abars = []
amax = max(max(v) for v in action.values())
for i, s in enumerate(SEG):
    y = 6 + i * 46
    abars.append(
        f'<text x="0" y="{y + 18}" font-size="12.5">{s} · {SEG_NAME[s]}</text>'
    )
    for k, (val, col, lab) in enumerate(
        [
            (action[s][0], "#2a78d6", "đến hạn mua lại"),
            (action[s][1], "#eb6834", "nguy cơ rời bỏ"),
        ]
    ):
        yy = y + 4 + k * 17
        w = val / amax * 260
        abars.append(
            f'<g data-tip="{s}: {vn(val)} khách {lab}"><rect x="200" y="{yy}" '
            f'width="{w:.1f}" height="13" rx="3" fill="{col}"/><text x="{206 + w:.1f}" '
            f'y="{yy + 11}" font-size="11.5" fill="{INK2}">{vn(val)}</text></g>'
        )
act = (
    f'<svg viewBox="0 0 520 {6 + 5 * 46}" width="100%">' + "".join(abars) + "</svg>"
    f'<div class="legend"><span><i class="sw" style="background:#2a78d6"></i>Đến hạn mua lại'
    f'</span><span><i class="sw" style="background:#eb6834"></i>Nguy cơ rời bỏ</span></div>'
)
CAMPAIGNS = [
    ("K1", "C1", "Đặc quyền VIP đa kênh", "Zalo OA, nhân viên cửa hàng"),
    ("K2", "C3", "Kích hoạt kênh thứ hai", "Zalo OA, SMS"),
    ("K3", "C3", "QR đặt trực tuyến lần đầu tại POS", "Tại quầy, Zalo OA"),
    ("K4", "C4", "Gói combo theo nhu cầu", "Zalo OA"),
    ("K5", "C2", "Voucher người theo dõi gian hàng", "Công cụ nội sàn"),
    ("K6", "C5", "Nhắc bổ sung sản phẩm", "Zalo OA, SMS"),
    ("K7", "*", "Tái kích hoạt R 181–720 ngày", "Zalo OA, SMS"),
]
trs = []
for k, s, name, channel in CAMPAIGNS:
    n, c = aud[k]
    segs = ",".join(sorted({sg for (kk, sg) in aud_seg if kk == k}))
    note = " (sàn tự quản lý)" if k == "K5" else ""
    trs.append(
        f'<tr data-seg="{segs}"><td><b>{k}</b></td><td>{s if s != "*" else "Mọi phân khúc"}'
        f'</td><td>{name}</td><td>{channel}</td><td class="n">{vn(n)}</td>'
        f'<td class="n">{vn(c)}{note}</td></tr>'
    )
chips = "".join(
    f'<button class="chip" aria-pressed="{str(s == "Tất cả").lower()}" '
    f'data-f="{s}">{s}</button>'
    for s in ["Tất cả"] + SEG
)
table = (
    f'<div class="chips" role="group" aria-label="Lọc theo phân khúc">{chips}</div>'
    f"<table><thead><tr><th>Mã</th><th>Phân khúc</th><th>Kịch bản</th><th>Kênh thực hiện"
    f'</th><th style="text-align:right">Quy mô</th><th style="text-align:right">Đủ điều '
    f'kiện liên hệ*</th></tr></thead><tbody>{"".join(trs)}</tbody></table>'
)
FILTER_JS = """
document.querySelectorAll('.chip').forEach(b=>b.addEventListener('click',()=>{
 document.querySelectorAll('.chip').forEach(x=>x.setAttribute('aria-pressed',x===b));
 const f=b.dataset.f;document.querySelectorAll('tbody tr').forEach(r=>{
  r.style.display=(f==='Tất cả'||r.dataset.seg.split(',').includes(f))?'':'none';});}));
"""
body2 = (
    f'<div class="grid kpis">{kpis2}</div>'
    f'<div class="grid" style="grid-template-columns:1fr 1.5fr">'
    f'<div class="card"><h2>Tệp cần hành động theo phân khúc<small>số khách, tập phân tích'
    f"</small></h2>{act}</div>"
    f'<div class="card"><h2>Kịch bản tự động K1–K7<small>gold.v_campaign_audience</small>'
    f'</h2>{table}<div class="foot">* Khách còn hiệu lực đồng ý nhận tiếp thị (mục đích '
    f"TIEP_THI) qua kênh sở hữu; tỷ lệ đồng ý là giả định minh họa. Tệp chỉ được xuất qua "
    f"hàm gold.fn_export_audience, SĐT và email băm SHA-256, mỗi lần xuất ghi vào "
    f"silver.audit_log.</div></div></div>"
    f'<div class="foot">Nguồn dữ liệu: PostgreSQL 16, CSDL kairo, schema gold '
    f"(VIEW gold.v_kpi, gold.v_campaign_audience, gold.v_pseudo_churn). Dữ liệu mô phỏng "
    f"của đề tài.</div><script>{FILTER_JS}</script>"
)
meta2 = (
    f"Ngày chốt dữ liệu 30/06/2026 · Làm mới sau ETL lúc {stamp} · "
    f"Người xem: vai trò kairo_marketing"
)
open(f"{OUT}/dashboard_tac_nghiep.html", "w", encoding="utf-8").write(
    page("KAIRO Gear · Dashboard tác nghiệp: việc cần làm hôm nay", meta2, body2)
)
json.dump(
    dict(
        kpi={k: v[1] for k, v in kpi.items()},
        campaigns=aud,
        action=action,
        c13=[c13_rev, c13_n],
    ),
    open(f"{OUT}/dashboard_data.json", "w"),
    ensure_ascii=False,
    indent=1,
)
print("ok", OUT)
