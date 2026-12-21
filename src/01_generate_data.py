"""
01_generate_data.py
Sinh bộ dữ liệu mô phỏng có kiểm soát cho kịch bản KAIRO Gear - chuỗi 3 cửa hàng
phụ kiện công nghệ (doanh nghiệp giả định) bán trên 4 kênh: cửa hàng (POS),
Fanpage Facebook/Zalo, Shopee, TikTok Shop.
- 18.940 khách hàng thật (ground truth), 5 nhóm hành vi tiềm ẩn
- 29.500 bản ghi khách hàng thô trên 4 kênh
- 60.000 đơn hàng, giai đoạn 01/01/2024 - 30/06/2026
Không chứa dữ liệu cá nhân của người thật. Seed cố định để tái lập.
"""

import json
import os
import random
import unicodedata
from datetime import date

import numpy as np
import pandas as pd

# SEED: tập chính 2026; hai tập kiểm định độc lập 2027 (D2) và 2028 (D3)
SEED = int(os.environ.get("SEED", 2026))
DATA = os.environ.get("DATA_ROOT", "./data")
# NOISE: "base" = kịch bản chính; "hard" = kiểm định sức chịu nhiễu (D3)
NOISE = os.environ.get("NOISE", "base")
# Xác suất các dạng nhiễu theo kịch bản (Bảng 1.1, Bảng PL2.7)
NOISE_LEVELS = {
    "base": dict(
        nick=0.384,
        fb_nick=0.35,
        shopee_short=0.18,
        typo=0.06,
        addr_typo=0.08,
        pos_addr=0.40,
        noacc_add=0.0,
    ),
    "hard": dict(
        nick=0.50,
        fb_nick=0.50,
        shopee_short=0.30,
        typo=0.12,
        addr_typo=0.15,
        pos_addr=0.20,
        noacc_add=0.15,
    ),
}
NOISE_CFG = NOISE_LEVELS[NOISE]
rng = np.random.default_rng(SEED)
random.seed(SEED)
BRONZE_DIR = f"{DATA}/bronze"
os.makedirs(BRONZE_DIR, exist_ok=True)
TRUTH_DIR = f"{DATA}/ground_truth"
os.makedirs(TRUTH_DIR, exist_ok=True)

N_PERSON = 18_940
CHANNELS = ["POS", "FANPAGE", "SHOPEE", "TIKTOK"]
REC_TARGET = {"POS": 6_480, "FANPAGE": 5_240, "SHOPEE": 9_870, "TIKTOK": 7_910}
DUP_RATE = {"POS": 0.048, "FANPAGE": 0.085, "SHOPEE": 0.023, "TIKTOK": 0.030}
ORD_TARGET = {"POS": 18_600, "FANPAGE": 9_400, "SHOPEE": 18_300, "TIKTOK": 13_700}
STORES = ["CH01", "CH02", "CH03"]  # 3 cửa hàng tại TP.HCM
START, T0 = date(2024, 1, 1), date(2026, 6, 30)
SPAN_MAX = (T0 - START).days

# ---------------- 1. Danh mục tên, địa chỉ ----------------
# fmt: off
SURNAMES = [
    "Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Võ", "Đặng", "Bùi",
    "Đỗ", "Hồ", "Ngô", "Dương", "Lý", "Đinh", "Trương", "Lâm", "Mai", "Tạ", "Cao",
    "Châu", "Tô",
]
SURNAME_P = np.array([
    38, 11, 9.5, 7, 3, 2.5, 4.5, 2.2, 2, 2, 2, 1.4, 1.3, 1.3, 1, .6, .8, .8, .7, .6, .4,
    .5, .4, .3,
])
# fmt: on
SURNAME_P /= SURNAME_P.sum()
# fmt: off
MIDDLE_F = [
    "Thị", "Ngọc", "Thu", "Thanh", "Minh", "Kim", "Bảo", "Phương", "Mỹ", "Hồng",
    "Khánh", "Diệu", "Như", "Quỳnh", "Gia", "Hoài", "Thùy", "Lan", "Bích", "Tường",
]
MIDDLE_M = [
    "Văn", "Minh", "Đức", "Quang", "Hoàng", "Thanh", "Gia", "Tuấn", "Hữu", "Công",
    "Nhật", "Anh", "Thành", "Xuân", "Ngọc", "Trọng", "Đình", "Bá", "Hoài", "Phước",
]
GIVEN_F = [
    "Anh", "Linh", "Trang", "Hà", "Ngọc", "Hương", "Thảo", "Phương", "Mai", "Lan",
    "Huyền", "Nhung", "Vy", "Uyên", "Hằng", "Trâm", "Nhi", "Quyên", "Yến", "Thủy",
    "Hạnh", "Hoa", "Giang", "Châu", "Tiên", "My", "Ngân", "Thư", "Dung", "Loan", "Oanh",
    "Tâm", "Diệp", "Xuân", "Khánh", "Hiền", "Trinh", "Duyên", "Hồng", "Như", "Ly",
    "Thy", "Trúc", "Vân", "Hân", "Nga", "Phượng", "Liên", "Kiều", "Đào",
]
GIVEN_M = [
    "Nam", "Hùng", "Dũng", "Tuấn", "Huy", "Khoa", "Phúc", "Long", "Minh", "Đạt", "Hiếu",
    "Sơn", "Thắng", "Trung", "Bảo", "Khang", "Quân", "Vinh", "Tài", "Lộc", "Phong",
    "Thịnh", "Nhân", "Kiên", "Duy", "Toàn", "Hưng", "Lâm", "Tú", "Vũ", "Thành", "Tiến",
    "Hải", "Hoàng", "Nghĩa", "Trí", "Hậu", "Thiện", "Khôi", "Kiệt",
]
NICKNAMES = [
    "Bin", "Tí", "Bơ", "Su", "Bi", "Ken", "Tôm", "Mít", "Gấu", "Moon", "Sunny", "Rin",
    "Kun", "Tèo", "Bon", "Shin", "Zin", "Win", "Gaming", "Tech", "Pro", "Official",
    "Store", "Mèo", "Cún", "Lucky", "Daisy", "Lily", "Mochi", "Kem",
]
# fmt: on
EMOJIS = [
    "🔥",
    "🎧",
    "⚡",
    "✨",
    "😎",
    "💯",
    "",
]
# fmt: off
PROV = {
    "Thành phố Hồ Chí Minh": .56, "Thành phố Hà Nội": .12, "Thành phố Đà Nẵng": .05,
    "Thành phố Cần Thơ": .06, "Thành phố Hải Phòng": .02, "Tỉnh Khánh Hòa": .04,
    "Tỉnh Đồng Nai": .08, "Tỉnh Lâm Đồng": .04, "Tỉnh Quảng Ninh": .01,
    "Thành phố Huế": .02,
}
# fmt: on
PROV_ALIAS = {
    "Thành phố Hồ Chí Minh": [
        "TP.HCM",
        "TP HCM",
        "HCM",
        "Hồ Chí Minh",
        "Sài Gòn",
        "TPHCM",
    ],
    "Thành phố Hà Nội": ["Hà Nội", "HN", "TP Hà Nội", "Ha Noi"],
    "Thành phố Đà Nẵng": ["Đà Nẵng", "ĐN", "Da Nang"],
    "Thành phố Cần Thơ": ["Cần Thơ", "Can Tho"],
    "Thành phố Hải Phòng": ["Hải Phòng", "HP"],
    "Tỉnh Khánh Hòa": ["Khánh Hòa", "Nha Trang"],
    "Tỉnh Đồng Nai": ["Đồng Nai"],
    "Tỉnh Lâm Đồng": ["Lâm Đồng", "Đà Lạt"],
    "Tỉnh Quảng Ninh": ["Quảng Ninh"],
    "Thành phố Huế": ["Huế", "Thừa Thiên Huế"],
}
# địa danh cũ trước sắp xếp 2025, nay thuộc TP.HCM
OLD_PROV_HCM = [
    "Bình Dương",
    "Bà Rịa - Vũng Tàu",
]
# fmt: off
STREETS = [
    "Lê Lợi", "Nguyễn Trãi", "Trần Hưng Đạo", "Hai Bà Trưng", "Lý Thường Kiệt",
    "Cách Mạng Tháng Tám", "Điện Biên Phủ", "Võ Văn Tần", "Nguyễn Thị Minh Khai",
    "Phan Xích Long", "Lê Văn Sỹ", "Nguyễn Văn Cừ", "Phạm Văn Đồng", "Hoàng Hoa Thám",
    "Lạc Long Quân", "Âu Cơ", "Cộng Hòa", "Trường Chinh", "Quang Trung", "Nguyễn Oanh",
    "Lê Đức Thọ", "Phan Văn Trị", "Xô Viết Nghệ Tĩnh", "Bạch Đằng", "Nguyễn Văn Linh",
    "Huỳnh Tấn Phát", "Kinh Dương Vương", "Tân Kỳ Tân Quý", "Lũy Bán Bích", "Tô Ký",
    "Nguyễn Huệ", "Pasteur", "Nam Kỳ Khởi Nghĩa", "Trần Quang Khải", "Đinh Tiên Hoàng",
    "Nguyễn Đình Chiểu", "Bà Triệu", "Kim Mã", "Cầu Giấy", "Xuân Thủy", "Láng Hạ",
    "Tây Sơn", "Giải Phóng", "Minh Khai", "Nguyễn Chí Thanh", "Hoàng Quốc Việt",
    "Trần Duy Hưng", "Lê Duẩn", "Ngô Quyền", "Hùng Vương", "Phan Chu Trinh",
    "Lê Thánh Tôn", "Nguyễn Văn Trỗi", "Hoàng Diệu", "Trần Phú", "Lê Hồng Phong",
    "Nguyễn Du", "Võ Thị Sáu", "Phan Đình Phùng", "Thống Nhất",
]
WARDS = [
    "Bến Nghé", "Bến Thành", "Tân Định", "Đa Kao", "Phú Nhuận", "Tân Sơn Nhì",
    "Bình Thạnh", "Gia Định", "Thủ Đức", "Hiệp Bình", "An Khánh", "Tân Hưng", "Phú Mỹ",
    "Ba Đình", "Hoàn Kiếm", "Đống Đa", "Cầu Giấy", "Láng", "Ô Chợ Dừa", "Kim Liên",
    "Hai Bà Trưng", "Bạch Mai", "Thanh Xuân", "Hoàng Mai", "Long Biên", "Tây Hồ",
    "Hải Châu", "Thanh Khê", "Sơn Trà", "Ngũ Hành Sơn", "Ninh Kiều", "Cái Khế",
    "An Hòa", "Tân An", "Xuân Khánh", "Hưng Lợi",
]
# fmt: on


def strip_acc(text):
    text = unicodedata.normalize("NFD", text).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


# ---------------- 2. Khách hàng thật (ground truth) ----------------
SEGMENTS = np.array(["C1", "C2", "C3", "C4", "C5"])
SEG_SHARE = np.array([0.098, 0.276, 0.189, 0.213, 0.224])
segment = rng.choice(SEGMENTS, N_PERSON, p=SEG_SHARE)
female = rng.random(N_PERSON) < 0.38
surname = rng.choice(SURNAMES, N_PERSON, p=SURNAME_P)
middle = np.where(
    female, rng.choice(MIDDLE_F, N_PERSON), rng.choice(MIDDLE_M, N_PERSON)
)
given = np.where(female, rng.choice(GIVEN_F, N_PERSON), rng.choice(GIVEN_M, N_PERSON))
full_names = [f"{a} {b} {c}" for a, b, c in zip(surname, middle, given)]
province_names = list(PROV)
province = rng.choice(
    province_names, N_PERSON, p=np.array(list(PROV.values())) / sum(PROV.values())
)
old_area = (province == "Thành phố Hồ Chí Minh") & (rng.random(N_PERSON) < 0.08)
# số điện thoại duy nhất
# fmt: off
prefixes = np.array([
    "090", "091", "093", "094", "096", "097", "098", "032", "033", "034", "035", "036",
    "037", "038", "039", "070", "076", "077", "078", "079", "081", "083", "084", "085",
    "086", "088", "089",
])
# fmt: on
phones = set()
while len(phones) < N_PERSON:
    prefix_draw = rng.choice(prefixes, N_PERSON)
    tail = rng.integers(0, 10**7, N_PERSON)
    phones.update(f"{pre}{num:07d}" for pre, num in zip(prefix_draw, tail))
phone = np.array(sorted(phones))[:N_PERSON]
rng.shuffle(phone)
has_email = rng.random(N_PERSON) < 0.72
email_domain = rng.choice(
    ["gmail.com", "gmail.com", "gmail.com", "yahoo.com", "outlook.com", "icloud.com"],
    N_PERSON,
)
# email là duy nhất cho mỗi người (gắn số thứ tự sáu chữ số)


def make_email(i, giv_name, sur_name, domain):
    local = f"{strip_acc(giv_name).lower()}.{strip_acc(sur_name).lower()[:2]}"
    return f"{local}{i:06d}@{domain}"


email = np.array(
    [
        make_email(i, giv_name, sur_name, domain) if has_mail else ""
        for i, (giv_name, sur_name, domain, has_mail) in enumerate(
            zip(given, surname, email_domain, has_email)
        )
    ]
)
house = rng.integers(1, 1000, N_PERSON)
alley = np.where(rng.random(N_PERSON) < 0.45, rng.integers(1, 200, N_PERSON), 0)
street = rng.choice(STREETS, N_PERSON)
REGION = {
    "Thành phố Hồ Chí Minh": WARDS[:13],
    "Thành phố Cần Thơ": WARDS[30:],
    "Tỉnh Đồng Nai": WARDS[:13],
    "Thành phố Hà Nội": WARDS[13:26],
    "Thành phố Hải Phòng": WARDS[13:26],
    "Tỉnh Quảng Ninh": WARDS[13:26],
}
# Đơn giản hóa của bộ mô phỏng: tên đường lấy chung một danh sách cho mọi tỉnh,
# còn nhãn địa danh cũ (OLD_PROV_HCM) không đồng bộ với phường, nên một phần địa chỉ
# là tổ hợp hư cấu (ví dụ phường nội thành đi kèm "Bà Rịa - Vũng Tàu"). Các tổ hợp
# này chỉ ảnh hưởng độ tương đồng chuỗi, không ảnh hưởng nhãn thật; giữ nguyên để
# tái lập đúng bộ dữ liệu của luận văn.
ward = np.array(
    [rng.choice(REGION.get(prov_name, WARDS[26:])) for prov_name in province]
)
reseller = np.zeros(N_PERSON, bool)
# khách sỉ: tiệm sửa chữa điện thoại
reseller_idx = rng.choice(
    np.where(np.isin(segment, ["C1", "C3"]))[0], 72, replace=False
)
reseller[reseller_idx] = True

persons = pd.DataFrame(
    dict(
        person_id=np.arange(N_PERSON),
        segment_true=segment,
        female=female,
        surname=surname,
        middle=middle,
        given=given,
        full_name=full_names,
        province=province,
        old_area=old_area,
        phone=phone,
        email=email,
        house=house,
        alley=alley,
        street=street,
        ward=ward,
        reseller=reseller,
    )
)

# ---------- 3. Gán kênh cho từng người (hiệu chỉnh để khớp số bản ghi) ----------
W_SEG = {
    "C1": [0.30, 0.30, 0.20, 0.20],
    "C2": [0.05, 0.10, 0.60, 0.25],
    "C3": [0.78, 0.14, 0.05, 0.03],
    "C4": [0.04, 0.05, 0.21, 0.70],
    "C5": [0.22, 0.20, 0.32, 0.26],
}
MULTI_P = {"C1": 1.0, "C2": 0.27, "C3": 0.15, "C4": 0.20, "C5": 0.13}
K_DIST = {
    "C1": ([2, 3, 4], [0.20, 0.45, 0.35]),
    "other": ([2, 3, 4], [0.47, 0.40, 0.13]),
}
unique_target = np.array([REC_TARGET[c] * (1 - DUP_RATE[c]) for c in CHANNELS])
is_multi = rng.random(N_PERSON) < np.vectorize(MULTI_P.get)(segment)
n_channels_of = np.ones(N_PERSON, int)
for seg_name in SEGMENTS:
    idx = np.where((segment == seg_name) & is_multi)[0]
    vals, p = K_DIST["C1"] if seg_name == "C1" else K_DIST["other"]
    n_channels_of[idx] = rng.choice(vals, len(idx), p=p)
# Chọn kênh bằng Gumbel-top-k; hiệu chỉnh hệ số kênh chan_scale để khớp số người
# duy nhất của mỗi kênh
chan_weight = np.array([W_SEG[seg_name] for seg_name in segment])
chan_scale = np.ones(4)
# 3 cửa hàng đặt tại TP.HCM: khách ở tỉnh khác hiếm khi mua trực tiếp tại cửa hàng
chan_weight[:, 0] *= np.where(
    (province == "Thành phố Hồ Chí Minh") | (province == "Tỉnh Đồng Nai"), 1.0, 0.03
)
gumbel_noise = rng.gumbel(size=(N_PERSON, 4))
for iteration in range(40):
    score = np.log(chan_weight * chan_scale) + gumbel_noise
    order = np.argsort(-score, axis=1)
    owns = np.zeros((N_PERSON, 4), bool)
    for k in range(4):
        selected = n_channels_of > k
        owns[np.where(selected)[0], order[selected, k]] = True
    unique_count = owns.sum(0)
    chan_scale *= (unique_target / unique_count) ** 0.7
persons[[f"own_{c}" for c in CHANNELS]] = owns

# ---------------- 4. Hành vi mua: F, R, span, AOV ----------------
F_MEAN = {"C1": 10.5, "C2": 3.8, "C3": 3.7, "C4": 1.8, "C5": 1.4}
AOV = {"C1": 420e3, "C2": 190e3, "C3": 330e3, "C4": 270e3, "C5": 310e3}
F = np.zeros(N_PERSON, int)
for seg_name in SEGMENTS:
    idx = np.where(segment == seg_name)[0]
    mean_f = F_MEAN[seg_name]
    F[idx] = 1 + rng.negative_binomial(2.5, 2.5 / (2.5 + mean_f - 1), len(idx))
F[reseller] = rng.integers(20, 45, reseller.sum())
F = np.maximum(F, owns.sum(1))
R = np.zeros(N_PERSON)
span = np.zeros(N_PERSON)
# Mỗi nhóm: (hàm sinh R - số ngày từ lần mua cuối, hàm sinh độ dài giai đoạn mua)
RECENCY_SPAN_DRAWS = {
    "C1": (lambda n: rng.exponential(22, n), lambda n: rng.uniform(300, 850, n)),
    "C2": (lambda n: 25 + rng.exponential(85, n), lambda n: rng.uniform(100, 700, n)),
    "C3": (lambda n: rng.exponential(55, n), lambda n: rng.uniform(150, 800, n)),
    "C4": (lambda n: rng.exponential(40, n), lambda n: rng.uniform(0, 150, n)),
    "C5": (lambda n: rng.uniform(280, 905, n), lambda n: rng.uniform(0, 300, n)),
}
for seg_name, (recency_draw, span_draw) in RECENCY_SPAN_DRAWS.items():
    idx = np.where(segment == seg_name)[0]
    R[idx] = recency_draw(len(idx))
    span[idx] = span_draw(len(idx))
R = np.clip(R, 0, SPAN_MAX).astype(int)
span = np.minimum(span, SPAN_MAX - R).astype(int)
span[F == 1] = 0

# ---------------- 5. Sinh đơn hàng ----------------
order_person = np.repeat(np.arange(N_PERSON), F)
order_rank = np.concatenate([np.arange(f) for f in F])
last_day = (SPAN_MAX - R)[order_person]
frac = np.where(
    order_rank == 0, 0.0, rng.random(len(order_person))
)  # đơn đầu = ngày gần nhất
day = last_day - (frac * span[order_person]).astype(int)
# kênh của đơn: đảm bảo mỗi kênh sở hữu có >= 1 đơn
owned_weight = owns * chan_weight * chan_scale
owned_lists = [np.where(row)[0] for row in owns]
cum_prob = np.cumsum(owned_weight / owned_weight.sum(1, keepdims=True), axis=1)
draw = rng.random(len(order_person))
order_channel = (draw[:, None] > cum_prob[order_person]).sum(1)
first_row = np.concatenate([[0], np.cumsum(F)[:-1]])
for k in range(4):
    selected = owns.sum(1) > k
    rows = first_row[selected] + k
    order_channel[rows] = np.array([owned_lists[i][k] for i in np.where(selected)[0]])
orders = pd.DataFrame(
    dict(person_id=order_person, day=day, ch=np.array(CHANNELS)[order_channel])
)
# hiệu chỉnh số đơn từng kênh về đúng mục tiêu
per_channel = []
for c in CHANNELS:
    channel_orders = orders[orders.ch == c]
    target = ORD_TARGET[c]
    if len(channel_orders) > target:
        nth_order = channel_orders.groupby("person_id").cumcount()
        removable = channel_orders.index[nth_order.values > 0].to_numpy()
        drop = rng.choice(removable, len(channel_orders) - target, replace=False)
        channel_orders = channel_orders.drop(drop)
    elif len(channel_orders) < target:
        extra = channel_orders.sample(
            target - len(channel_orders), replace=True, random_state=SEED
        ).copy()
        extra["day"] = np.maximum(extra["day"] - rng.integers(1, 120, len(extra)), 0)
        channel_orders = pd.concat([channel_orders, extra])
    per_channel.append(channel_orders)
orders = pd.concat(per_channel).reset_index(drop=True)
orders["order_date"] = pd.to_datetime(START) + pd.to_timedelta(orders["day"], "D")
order_segment = segment[orders.person_id]
expected_aov = (
    np.vectorize(AOV.get)(order_segment)
    * orders.ch.map(
        {"POS": 1.15, "FANPAGE": 1.05, "SHOPEE": 0.85, "TIKTOK": 0.92}
    ).values
)
expected_aov = np.where(reseller[orders.person_id], 1.6e6, expected_aov)
gross = np.round(rng.lognormal(np.log(expected_aov) - 0.5**2 / 2, 0.5) / 1000) * 1000
voucher_prob = (
    orders.ch.map({"POS": 0.15, "FANPAGE": 0.30, "SHOPEE": 0.70, "TIKTOK": 0.60}).values
    + pd.Series(order_segment)
    .map({"C1": -0.15, "C2": 0.25, "C3": -0.07, "C4": 0.02, "C5": 0})
    .values
)
used_voucher = rng.random(len(orders)) < np.clip(voucher_prob, 0.02, 0.97)
discount = np.where(
    used_voucher,
    np.round(gross * rng.uniform(0.08, 0.30, len(orders)) / 1000) * 1000,
    0,
)
status = rng.choice(
    ["COMPLETED", "CANCELLED", "RETURNED"], len(orders), p=[0.955, 0.025, 0.02]
)
partial_return = np.where(
    (status == "COMPLETED") & (rng.random(len(orders)) < 0.03),
    np.round(gross * rng.uniform(0.1, 0.5, len(orders)) / 1000) * 1000,
    0,
)
orders = orders.assign(
    gross_amount=gross,
    discount_amount=discount,
    voucher_used=used_voucher,
    status=status,
    return_amount=partial_return,
)


# ---------- 6. Bản ghi khách hàng nguồn (account) + trùng lặp nội kênh ----------
def vn_noise_name(person, channel):
    """Biến thể họ tên theo đặc thù kênh."""
    sur_name, mid_name, given_name = person.surname, person.middle, person.given
    draw = rng.random()
    if channel == "TIKTOK" and draw < NOISE_CFG["nick"]:
        nick = random.choice(NICKNAMES)
        return random.choice(
            [
                f"{given_name} {nick}",
                nick,
                f"{nick} {random.choice(EMOJIS)}",
                f"{nick}{rng.integers(1, 99)}",
            ]
        ).strip()
    if (
        channel == "FANPAGE" and draw < NOISE_CFG["fb_nick"]
    ):  # tên hiển thị Facebook/Zalo: đảo tên-họ, tên gọi, biệt danh
        nick = random.choice(NICKNAMES)
        return random.choice(
            [
                f"{given_name} {sur_name}",
                f"{mid_name} {given_name}",
                f"{given_name} {nick}",
                f"{nick} {given_name}",
                f"{strip_acc(given_name)} {strip_acc(sur_name)}",
                f"{given_name} {sur_name} {random.choice(EMOJIS)}",
                nick,
            ]
        ).strip()
    if channel == "SHOPEE" and draw < NOISE_CFG["shopee_short"]:
        handle = f"{strip_acc(given_name).lower()}{strip_acc(sur_name).lower()}"
        handle += str(rng.integers(80, 99))
        return random.choice(
            [
                f"{given_name}",
                f"{'Chị' if person.female else 'Anh'} {given_name}",
                f"{sur_name} {given_name}",
                f"C. {given_name}",
                handle,
            ]
        )
    name = f"{sur_name} {mid_name} {given_name}"
    variant = rng.random()
    if variant < 0.10:
        name = f"{sur_name} {mid_name[0]}. {given_name}"
    elif variant < 0.18:
        name = f"{sur_name} {given_name}"
    elif variant < 0.22:
        name = f"{given_name} {sur_name}"
    elif variant < 0.25:
        name = f"{sur_name[:2]} {mid_name} {given_name}"
    if (
        rng.random()
        < {"POS": 0.45, "FANPAGE": 0.30, "SHOPEE": 0.30, "TIKTOK": 0.25}[channel]
        + NOISE_CFG["noacc_add"]
    ):
        name = strip_acc(name)
    if rng.random() < NOISE_CFG["typo"] and len(name) > 6:  # lỗi gõ
        cut = rng.integers(1, len(name) - 1)
        name = name[:cut] + name[cut + 1 :]
    if rng.random() < 0.15:
        name = name.upper() if rng.random() < 0.5 else name.lower()
    if rng.random() < 0.10:
        name = unicodedata.normalize("NFD", name)
    return name


def fmt_phone(phone_no):
    draw = rng.random()
    if draw < 0.55:
        return phone_no
    if draw < 0.70:
        return f"+84{phone_no[1:]}"
    if draw < 0.80:
        return f"84{phone_no[1:]}"
    if draw < 0.90:
        return f"{phone_no[:4]}.{phone_no[4:7]}.{phone_no[7:]}"
    return f"{phone_no[:4]} {phone_no[4:7]} {phone_no[7:]}"


def make_address(person, channel):
    house_no = (
        f"{person.house}/{person.alley}"
        if person.alley and rng.random() < 0.85
        else f"{person.house}"
    )
    street_name = person.street
    ward_text = random.choice(
        [
            f"P. {person.ward}",
            f"Phường {person.ward}",
            f"P.{person.ward}",
            f"phường {person.ward}",
            person.ward,
        ]
    )
    prov_text = (
        random.choice(PROV_ALIAS[person.province])
        if rng.random() < 0.6
        else person.province
    )
    if person.old_area and rng.random() < 0.5:
        prov_text = random.choice(OLD_PROV_HCM)
    text = random.choice(
        [
            f"{house_no} {street_name}, {ward_text}, {prov_text}",
            f"{house_no} đường {street_name}, {ward_text}, {prov_text}",
            f"Số {house_no} {street_name}, {ward_text}, {prov_text}",
            f"{house_no} {street_name} {ward_text} {prov_text}",
        ]
    )
    if (
        rng.random()
        < {"POS": 0.5, "FANPAGE": 0.35, "SHOPEE": 0.25, "TIKTOK": 0.30}[channel]
        + NOISE_CFG["noacc_add"]
    ):
        text = strip_acc(text)
    if rng.random() < NOISE_CFG["addr_typo"] and len(text) > 10:
        cut = rng.integers(3, len(text) - 3)
        text = text[:cut] + text[cut + 1 :]
    return text, prov_text


def mask_phone(phone_no):
    return random.choice(
        [
            f"84******{phone_no[-2:]}",
            f"(+84)*******{phone_no[-2:]}",
            f"*******{phone_no[-2:]}",
        ]
    )


persons_by_id = persons.set_index("person_id")
records = []
next_rid = 0
for ch_idx, c in enumerate(CHANNELS):
    owners = np.where(owns[:, ch_idx])[0]
    n_dup = REC_TARGET[c] - len(owners)
    dup_weight = F[owners].astype(float)
    dup_weight /= dup_weight.sum()
    dups = rng.choice(owners, n_dup, replace=True, p=dup_weight)
    for person_idx, is_dup in list(zip(owners, [0] * len(owners))) + list(
        zip(dups, [1] * len(dups))
    ):
        person = persons_by_id.loc[person_idx]
        address, prov_text = make_address(person, c)
        record = dict(
            record_id=next_rid,
            channel=c,
            person_id=int(person_idx),
            is_dup=is_dup,
            name=vn_noise_name(person, c),
        )
        if c == "POS":
            record.update(
                phone=fmt_phone(person.phone) if rng.random() > 0.038 else "",
                email=person.email if (person.email and rng.random() < 0.40) else "",
                address=address if rng.random() < NOISE_CFG["pos_addr"] else "",
                store=random.choice(STORES),
                member_type=(
                    "SI"
                    if person.reseller
                    else random.choice(["THUONG", "THUONG", "THAN_THIET"])
                ),
            )
        elif c == "FANPAGE":
            # đơn chốt qua tin nhắn, nhân viên ghi vào bảng tính: luôn hỏi SĐT, địa chỉ
            record.update(
                phone=fmt_phone(person.phone) if rng.random() > 0.03 else "",
                email="",
                address=address if rng.random() < 0.96 else "",
                platform=(
                    ("Zalo" if rng.random() < 0.5 else "Facebook")
                    if is_dup
                    else ("Facebook" if rng.random() < 0.7 else "Zalo")
                ),
            )
        else:
            record.update(phone=mask_phone(person.phone), email="", address=address)
        records.append(record)
        next_rid += 1
records_df = pd.DataFrame(records)

# gán đơn hàng vào account cụ thể (tài khoản chính 70%)
accounts = records_df[["record_id", "channel", "person_id", "is_dup"]]
primary_rec = (
    accounts[accounts.is_dup == 0].set_index(["person_id", "channel"]).record_id
)
dup_recs = (
    accounts[accounts.is_dup == 1]
    .groupby(["person_id", "channel"])
    .record_id.apply(list)
)
order_primary = primary_rec.reindex(
    pd.MultiIndex.from_arrays([orders.person_id, orders.ch])
).values
order_record = order_primary.copy()
has_dup = pd.MultiIndex.from_arrays([orders.person_id, orders.ch]).isin(dup_recs.index)
use_dup = has_dup & (rng.random(len(orders)) < 0.30)
dup_lookup = dup_recs.to_dict()
order_record[use_dup] = [
    random.choice(dup_lookup[(pid, chan)])
    for pid, chan in zip(orders.person_id[use_dup], orders.ch[use_dup])
]
orders["record_id"] = order_record.astype(int)
# đảm bảo mỗi tài khoản trùng có ít nhất 1 đơn
missing = set(records_df.loc[records_df.is_dup == 1, "record_id"]) - set(
    orders.record_id
)
for rec_id in missing:
    pid, chan = records_df.loc[rec_id, ["person_id", "channel"]]
    candidates = orders.index[
        (orders.person_id == pid)
        & (orders.ch == chan)
        & (orders.record_id == primary_rec[(pid, chan)])
    ]
    if len(candidates) > 1:
        orders.loc[candidates[0], "record_id"] = rec_id
orders["order_id"] = np.arange(len(orders))


# ---------------- 7. Ghi tầng Bronze theo lược đồ riêng từng kênh ----------------
def write_csv(df, name):
    df.to_csv(f"{BRONZE_DIR}/{name}.csv", index=False, encoding="utf-8")


write_csv(
    records_df[records_df.channel == "POS"].rename(
        columns=dict(
            record_id="ma_the",
            name="ho_ten",
            phone="sdt",
            address="dia_chi",
            store="ma_cua_hang",
            member_type="loai_kh",
        )
    )[["ma_the", "ho_ten", "sdt", "email", "dia_chi", "ma_cua_hang", "loai_kh"]],
    "pos_khach_hang",
)
write_csv(
    records_df[records_df.channel == "FANPAGE"].rename(
        columns=dict(
            record_id="ma_kh",
            name="ten_hien_thi",
            platform="nen_tang",
            phone="sdt",
            address="dia_chi",
        )
    )[["ma_kh", "ten_hien_thi", "nen_tang", "sdt", "dia_chi"]],
    "fanpage_khach_hang",
)
write_csv(
    records_df[records_df.channel == "SHOPEE"].rename(
        columns=dict(
            record_id="buyer_username",
            name="recipient_name",
            phone="recipient_phone",
            address="shipping_address",
        )
    )[["buyer_username", "recipient_name", "recipient_phone", "shipping_address"]],
    "shopee_buyers",
)
write_csv(
    records_df[records_df.channel == "TIKTOK"].rename(
        columns=dict(
            record_id="buyer_id",
            name="recipient_name",
            phone="phone_masked",
            address="delivery_address",
        )
    )[["buyer_id", "recipient_name", "phone_masked", "delivery_address"]],
    "tiktok_buyers",
)
order_cols = orders[
    [
        "order_id",
        "record_id",
        "ch",
        "order_date",
        "gross_amount",
        "discount_amount",
        "return_amount",
        "voucher_used",
        "status",
    ]
]
for c in CHANNELS:
    write_csv(order_cols[order_cols.ch == c].drop(columns="ch"), f"{c.lower()}_orders")
records_df.to_parquet(f"{TRUTH_DIR}/records_truth.parquet")
persons.to_parquet(f"{TRUTH_DIR}/persons.parquet")
orders.to_parquet(f"{TRUTH_DIR}/orders_truth.parquet")

summary = {
    c: dict(
        records=int((records_df.channel == c).sum()),
        dup_records=int(((records_df.channel == c) & (records_df.is_dup == 1)).sum()),
        orders=int((orders.ch == c).sum()),
        gmv_billion=round(orders.loc[orders.ch == c, "gross_amount"].sum() / 1e9, 2),
    )
    for c in CHANNELS
}
summary["TOTAL"] = dict(
    records=len(records_df),
    orders=len(orders),
    persons=N_PERSON,
    persons_multichannel=int((owns.sum(1) >= 2).sum()),
    gmv_billion=round(orders.gross_amount.sum() / 1e9, 2),
    aov=round(orders.gross_amount.mean()),
)
print(json.dumps(summary, indent=1, ensure_ascii=False))
json.dump(
    summary, open(f"{DATA}/summary_generate.json", "w"), indent=1, ensure_ascii=False
)
