"""
02_etl_entity_resolution.py
Tầng Bronze -> Silver: chuẩn hóa, phân khối, so khớp (Jaro–Winkler, Levenshtein),
chấm điểm Fellegi-Sunter, gom cụm Union-Find, tạo Golden Record; đánh giá P/R/F1.
"""

import json
import os
import re
import time
import unicodedata

import numpy as np
import pandas as pd
from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz.process import cpdist

DATA = os.environ.get("DATA_ROOT", "./data")
# Kiểm định độc lập: dùng nguyên trọng số m, u, λ của tập chính (không ước lượng lại)
WEIGHTS_IN = os.environ.get("WEIGHTS_IN")
# Cách dùng tỉnh/thành khi so khớp:
#   "strict" - (mặc định) mã tỉnh gán theo vị trí cửa hàng cho bản ghi POS thiếu địa
#              chỉ chỉ dùng để phân khối (prov_block); bước so khớp chỉ dùng tỉnh đọc
#              từ địa chỉ thật (prov_match), thiếu thì trọng số bằng 0;
#   "hint"   - cấu hình bản trước, giữ lại để đối chứng: mã gán dùng cả khi so khớp.
PROV_MATCH = os.environ.get("PROV_MATCH", "strict")
assert PROV_MATCH in ("hint", "strict")
# Cách mã hóa bằng chứng SĐT:
#   "tiered" - (mặc định) một biến ba mức: 2 = SĐT đầy đủ khớp, 1 = chỉ hai số cuối
#              khớp (ít nhất một phía bị che), 0 = không khớp; tránh cộng trùng;
#   "split"  - cấu hình bản trước, giữ lại để đối chứng: hai biến phone_full và
#              phone_last2 được cộng riêng.
PHONE_MODEL = os.environ.get("PHONE_MODEL", "tiered")
assert PHONE_MODEL in ("tiered", "split")
# Luật nghiệp vụ: cặp có SĐT đầy đủ khớp không bị loại tự động, ít nhất vào REVIEW
PHONE_FLOOR = os.environ.get("PHONE_FLOOR", "1") == "1"
BRONZE_DIR = f"{DATA}/bronze"
SILVER_DIR = f"{DATA}/silver"
os.makedirs(SILVER_DIR, exist_ok=True)
TRUTH_DIR = f"{DATA}/ground_truth"
T_UPPER, T_LOWER = 0.86, 0.62
rng = np.random.default_rng(7)
t_start = time.time()


# ---------- 1. Extract + ánh xạ lược đồ chung ----------
def read_bronze(name):
    return pd.read_csv(f"{BRONZE_DIR}/{name}.csv", dtype=str, keep_default_na=False)


pos = read_bronze("pos_khach_hang").rename(
    columns=dict(
        ma_the="src_id",
        ho_ten="name",
        sdt="phone",
        dia_chi="address",
        loai_kh="member_type",
    )
)
# 3 cửa hàng đều ở TP.HCM: gợi ý tỉnh khi bản ghi POS thiếu địa chỉ
pos["prov_hint"] = "Thành phố Hồ Chí Minh"
fanpage = read_bronze("fanpage_khach_hang").rename(
    columns=dict(ma_kh="src_id", ten_hien_thi="name", sdt="phone", dia_chi="address")
)
shopee = read_bronze("shopee_buyers").rename(
    columns=dict(
        buyer_username="src_id",
        recipient_name="name",
        recipient_phone="phone",
        shipping_address="address",
    )
)
tiktok = read_bronze("tiktok_buyers").rename(
    columns=dict(
        buyer_id="src_id",
        recipient_name="name",
        phone_masked="phone",
        delivery_address="address",
    )
)
for frame, channel in [
    (pos, "POS"),
    (fanpage, "FANPAGE"),
    (shopee, "SHOPEE"),
    (tiktok, "TIKTOK"),
]:
    frame["channel"] = channel
records = pd.concat([pos, fanpage, shopee, tiktok], ignore_index=True).fillna("")
records["src_id"] = records["src_id"].astype(int)
records["member_type"] = records["member_type"].replace("", "N/A")


# ---------- 2. Transform: chuẩn hóa ----------
def to_nfc(text):
    return unicodedata.normalize("NFC", text)


def strip_accents(text):
    text = unicodedata.normalize("NFD", text).replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


TITLES = r"^(chi|anh|em|co|c\.|a\.|ms|mr|mrs|ba|ong)\s+"


def norm_name(raw):
    raw = strip_accents(to_nfc(raw)).lower()
    raw = re.sub(r"[^a-z\s\.]", " ", raw)
    raw = re.sub(TITLES, "", raw.strip())
    raw = re.sub(r"\.", " ", raw)
    return re.sub(r"\s+", " ", raw).strip()


# Hợp nhất phụ âm đầu dễ nhầm khi gõ/đọc (sau khi bỏ dấu), xét theo thứ tự
PHONETIC_RULES = [
    ("ngh", "ng"),
    ("gh", "g"),
    ("ph", "f"),
    ("th", "t"),
    ("tr", "c"),
    ("ch", "c"),
    ("gi", "z"),
    ("d", "z"),
    ("qu", "k"),
    ("k", "k"),
    ("c", "k"),
    ("x", "s"),
    ("y", "i"),
]


def phonetic_key(token):
    """Khóa ngữ âm tiếng Việt đơn giản (sau khi bỏ dấu)."""
    key = token
    for prefix, replacement in PHONETIC_RULES:
        if key.startswith(prefix):
            key = replacement + key[len(prefix) :]
            break
    return key


def norm_phone(raw):
    digits = re.sub(r"[^\d\*]", "", raw)
    if not digits:
        return "", ""
    last2 = re.sub(r"\D", "", digits)[-2:]
    if "*" in digits:
        return "", last2
    if digits.startswith("84") and len(digits) == 11:
        digits = "0" + digits[2:]
    return (digits if len(digits) == 10 else ""), last2


# fmt: off
# alias -> tên chuẩn (sau sắp xếp ĐVHC 2025)
PROV_MAP = {
    "thanh pho ho chi minh": "HCM", "tp.hcm": "HCM", "tp hcm": "HCM", "tphcm": "HCM",
    "hcm": "HCM", "ho chi minh": "HCM", "sai gon": "HCM", "binh duong": "HCM",
    "ba ria - vung tau": "HCM", "thanh pho ha noi": "HN", "tp ha noi": "HN",
    "ha noi": "HN", "hn": "HN", "thanh pho da nang": "DN", "da nang": "DN", "dn": "DN",
    "thanh pho can tho": "CT", "can tho": "CT", "thanh pho hai phong": "HP",
    "hai phong": "HP", "hp": "HP", "tinh khanh hoa": "KH", "khanh hoa": "KH",
    "nha trang": "KH", "tinh dong nai": "DNA", "dong nai": "DNA", "tinh lam dong": "LD",
    "lam dong": "LD", "da lat": "LD", "tinh quang ninh": "QN", "quang ninh": "QN",
    "thanh pho hue": "HUE", "thua thien hue": "HUE", "hue": "HUE",
}
# fmt: on
ALIASES = sorted(PROV_MAP, key=len, reverse=True)


def norm_addr(raw):
    text = strip_accents(to_nfc(raw)).lower()
    prov = ""
    for alias in ALIASES:
        if (
            text.rstrip().endswith(alias)
            or f", {alias}" in text
            or f" {alias}" == text[-len(alias) - 1 :]
        ):
            prov = PROV_MAP[alias]
            text = text[: text.rfind(alias)]
            break
    text = re.sub(r"\bphuong\b|\bp\.\s*|\bp\s", " p ", text)
    text = re.sub(r"\bduong\b|\bso\b", " ", text)
    text = re.sub(r"[,\.]", " ", text)
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text).strip()
    parsed = re.match(r"(\d+(?:/\d+)?)\s+(.*)", text)
    house, rest = (parsed.group(1), parsed.group(2)) if parsed else ("", text)
    street = rest.split(" p ")[0].strip()
    return text, prov, house, street


records["name_n"] = records["name"].map(norm_name)
name_tokens = records["name_n"].str.split()
records["surname"] = name_tokens.map(lambda t: t[0] if len(t) >= 2 else "")
records["given"] = name_tokens.map(lambda t: t[-1] if t else "")
records["given_ph"] = records["given"].map(phonetic_key)
records["sur_ph"] = records["surname"].map(phonetic_key)
phone_parts = records["phone"].map(norm_phone)
records["phone_full"] = phone_parts.str[0]
records["phone_last2"] = phone_parts.str[1]
records["email_n"] = records["email"].str.strip().str.lower()
addr_parts = records["address"].map(norm_addr)
records["addr_n"] = addr_parts.str[0]
records["house"] = addr_parts.str[2]
records["street"] = addr_parts.str[3]
records["prov_match"] = addr_parts.str[1]  # tỉnh đọc được từ chính địa chỉ của bản ghi
prov_hint_code = records["prov_hint"].map(
    lambda s: PROV_MAP.get(strip_accents(to_nfc(s)).lower().strip(), "") if s else ""
)
records["prov_block"] = records["prov_match"].where(
    records["prov_match"] != "", prov_hint_code
)
if PROV_MATCH == "hint":
    records["prov_match"] = records["prov_block"]
records["street_key"] = records["street"].str.replace(" ", "", regex=False).str[:6]
records["house_main"] = records["house"].str.split("/").str[0]
records = records.reset_index(drop=True)
records["rid"] = records.index
n_records = len(records)
prov_missing = (records.prov_block == "").mean()
print(f"[norm] {n_records} records; prov missing: {prov_missing:.3%}")


# ---------- 3. Phân khối (multi-pass blocking) ----------
def pairs_from_key(key, cap=None):
    keyed = records.loc[key != "", ["rid"]].assign(k=key[key != ""])
    block_size = keyed.groupby("k").rid.transform("size")
    if cap:
        keyed = keyed[block_size <= cap]
    keyed = keyed[keyed.groupby("k").rid.transform("size") > 1]
    pairs = keyed.merge(keyed, on="k")
    pairs = pairs[pairs.rid_x < pairs.rid_y]
    return pairs[["rid_x", "rid_y"]]


def make_key(*cols):
    parts = [records[col] if isinstance(col, str) else col for col in cols]
    all_present = np.logical_and.reduce([part != "" for part in parts])
    key = parts[0]
    for part in parts[1:]:
        key = key + "|" + part
    return key.where(all_present, "")


BLOCK_KEYS = {
    "B1_tinh+2so_cuoi+ten": make_key(
        "prov_block", "phone_last2", records.given_ph.str[:2]
    ),
    "B2_tinh+ho+ten_ngu_am": make_key("prov_block", "sur_ph", "given_ph"),
    "B3_tinh+so_nha+duong": make_key("prov_block", "house_main", "street_key"),
    "B4_sdt_day_du": records.phone_full,
    "B5_email": records.email_n,
}
cand = []
blk_stats = {}
for key_name, key_values in BLOCK_KEYS.items():
    pairs = pairs_from_key(key_values, cap=200 if key_name.startswith("B2") else None)
    cand.append(pairs)
    blk_stats[key_name] = len(pairs)
cand = pd.concat(cand).drop_duplicates().reset_index(drop=True)
full_pairs = n_records * (n_records - 1) // 2
RR = 1 - len(cand) / full_pairs
truth = pd.read_parquet(f"{TRUTH_DIR}/records_truth.parquet")[
    ["record_id", "person_id"]
]
pid_by_src = dict(zip(truth.record_id, truth.person_id))
records["person_id"] = records.src_id.map(pid_by_src)
person_of = records.person_id.values
cand["is_match"] = person_of[cand.rid_x] == person_of[cand.rid_y]
true_pairs = int(
    (records.groupby("person_id").size().pipe(lambda s: s * (s - 1) // 2)).sum()
)
PC = cand.is_match.sum() / true_pairs
print(f"[block] candidate pairs {len(cand):,}; RR={RR:.5%}; PC={PC:.4f}")

# ---------- 4. So sánh thuộc tính ----------
middle_names = (
    records.name_n.str.split()
    .map(lambda t: " ".join(t[1:-1]) if len(t) >= 3 else "")
    .values
)


def compare(idx_a, idx_b):
    """Tạo vector so sánh gamma cho các cặp (idx_a[i], idx_b[i]).

    Mức -1 nghĩa là thuộc tính thiếu hoặc bị che ở ít nhất một phía.
    """

    def both_present(feature):
        return (records[feature].values[idx_a] != "") & (
            records[feature].values[idx_b] != ""
        )

    gamma = pd.DataFrame(index=np.arange(len(idx_a)))
    jw_sim = cpdist(
        records.name_n.values[idx_a],
        records.name_n.values[idx_b],
        scorer=JaroWinkler.normalized_similarity,
        workers=-1,
    )
    # So khớp họ tên theo thành phần (họ - đệm - tên) để họ phổ biến như "Nguyễn"
    # không làm phồng điểm Jaro–Winkler của cả chuỗi
    given_match = (
        cpdist(
            records.given.values[idx_a],
            records.given.values[idx_b],
            scorer=JaroWinkler.normalized_similarity,
            workers=-1,
        )
        >= 0.90
    )
    sur_eq = (records.sur_ph.values[idx_a] == records.sur_ph.values[idx_b]) & (
        records.surname.values[idx_a] != ""
    )
    mid_a, mid_b = middle_names[idx_a], middle_names[idx_b]
    mid_ok = np.array(
        [
            (x == y)
            or (x != "" and y != "" and x[0] == y[0] and (len(x) <= 2 or len(y) <= 2))
            for x, y in zip(mid_a, mid_b)
        ],
        bool,
    )
    mid_both = (mid_a != "") & (mid_b != "")
    name_level = np.where(
        given_match & sur_eq & mid_both & mid_ok,
        3,
        np.where(given_match & sur_eq & ~mid_both, 2, np.where(given_match, 1, 0)),
    )
    gamma["name"] = np.where(both_present("name_n"), name_level, -1)
    lev_sim = cpdist(
        records.addr_n.values[idx_a],
        records.addr_n.values[idx_b],
        scorer=Levenshtein.normalized_similarity,
        workers=-1,
    )
    house_match = (
        records.house_main.values[idx_a] == records.house_main.values[idx_b]
    ) & (records.house_main.values[idx_a] != "")
    gamma["addr"] = np.where(
        both_present("addr_n"),
        np.where(
            house_match & (lev_sim >= 0.80),
            2,
            np.where((house_match & (lev_sim >= 0.60)) | (lev_sim >= 0.92), 1, 0),
        ),
        -1,
    )
    for feature, column in [
        ("phone_full", "phone_full"),
        ("phone_last2", "phone_last2"),
        ("email", "email_n"),
        ("prov", "prov_match"),
    ]:
        gamma[feature] = np.where(
            both_present(column),
            (records[column].values[idx_a] == records[column].values[idx_b]).astype(
                int
            ),
            -1,
        )
    # SĐT ba mức: nếu cả hai phía có số đầy đủ thì chỉ xét số đầy đủ; nếu ít nhất
    # một phía bị che thì xét hai số cuối. Mỗi cặp chỉ nhận một mức bằng chứng SĐT.
    gamma["phone"] = np.where(
        gamma.phone_full != -1,
        np.where(gamma.phone_full == 1, 2, 0),
        np.where(gamma.phone_last2 != -1, gamma.phone_last2, -1),
    )
    return gamma, jw_sim, lev_sim


if PHONE_MODEL == "tiered":
    FS_FEATURES = ["name", "addr", "phone", "email", "prov"]
else:
    FS_FEATURES = ["name", "addr", "phone_full", "phone_last2", "email", "prov"]


gamma, jw_name, lev_addr = compare(cand.rid_x.values, cand.rid_y.values)
gamma.index = cand.index
cand["jw_name"] = jw_name
cand["lev_addr"] = lev_addr
print(f"[compare] {time.time() - t_start:.0f}s")

# ---------- 5. Ước lượng tham số Fellegi–Sunter ----------
# m_k: ước lượng trên 1.500 cặp TRÙNG KHỚP do người gán nhãn (lấy từ tập ứng viên)
# u_k: ước lượng trên 200.000 cặp NGẪU NHIÊN toàn không gian (gần như chắc chắn
#      không trùng), theo cách làm kinh điển của Fellegi–Sunter
if WEIGHTS_IN:
    frozen = json.load(open(WEIGHTS_IN))
    weights = {
        feature: {int(level): v for level, v in lvl_weights.items()}
        for feature, lvl_weights in frozen["weights"].items()
    }
    lambda_est = frozen["lambda_prior"]
    feat_cols = []
else:
    labeled = cand[cand.is_match].sample(1500, random_state=1)
    rand_a = rng.integers(0, n_records, 200_000)
    rand_b = rng.integers(0, n_records, 200_000)
    distinct = rand_a != rand_b
    gamma_random, _, _ = compare(rand_a[distinct], rand_b[distinct])
    # λ: tỷ lệ trùng khớp tiên nghiệm trên toàn không gian
    #    = (tỷ lệ trùng trong mẫu 1.500 cặp ứng viên) x |C_block| / |C_full|
    lambda_est = (
        cand.is_match.sample(1500, random_state=2).mean() * len(cand) / full_pairs
    )
    weights = {}
    feat_cols = FS_FEATURES
for feature in feat_cols:
    gamma_m = gamma.loc[labeled.index, feature]
    gamma_u = gamma_random[feature]
    levels = sorted(set(gamma[feature].unique()) - {-1})
    level_weights = {}
    for level in levels:
        m_k = ((gamma_m == level).sum() + 0.5) / (
            (gamma_m != -1).sum() + 0.5 * len(levels)
        )
        u_k = ((gamma_u == level).sum() + 0.5) / (
            (gamma_u != -1).sum() + 0.5 * len(levels)
        )
        level_weights[int(level)] = dict(
            m=round(float(m_k), 5),
            u=round(float(u_k), 6),
            w=round(float(np.log2(m_k / u_k)), 3),
        )
    weights[feature] = level_weights
total_weight = np.zeros(len(cand))
for feature, level_weights in weights.items():
    values = gamma[feature].values
    total_weight += np.select(
        [values == level for level in level_weights],
        [level_weights[level]["w"] for level in level_weights],
        0.0,
    )
cand["W"] = total_weight
# Xác suất hậu nghiệm trùng khớp (Bayes): S = λ·2^W / (λ·2^W + 1 - λ)
LAMBDA = float(lambda_est)
cand["S"] = 1 / (1 + (1 - LAMBDA) / LAMBDA * np.power(2.0, -total_weight))
# Gộp tự động cần thêm ít nhất một bằng chứng định danh mạnh: SĐT đầy đủ, email,
# hoặc hai số cuối SĐT đi kèm họ tên (mức >= 2) hay địa chỉ (mức 2)
strong = (
    (gamma.phone_full == 1)
    | (gamma.email == 1)
    | ((gamma.phone_last2 == 1) & ((gamma.name >= 2) | (gamma.addr == 2)))
)
cand["strong"] = strong.values
review_floor = (gamma.phone_full == 1).values if PHONE_FLOOR else False
cand["decision"] = np.where(
    (cand.S >= T_UPPER) & strong,
    "MATCH",
    np.where((cand.S >= T_LOWER) | review_floor, "REVIEW", "NONMATCH"),
)
floor_added = int(((cand.S < T_LOWER) & review_floor).sum()) if PHONE_FLOOR else 0
print(f"[score] decisions: {cand.decision.value_counts().to_dict()}")

cand.join(gamma.add_prefix("f_")).to_parquet(f"{SILVER_DIR}/candidate_pairs.parquet")


# ---------- 6. Union-Find & đánh giá ----------
class UnionFind:
    def __init__(self, size):
        self.parent = np.arange(size)
        self.rank = np.zeros(size, int)

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, x, y):
        x, y = self.find(x), self.find(y)
        if x == y:
            return
        if self.rank[x] < self.rank[y]:
            x, y = y, x
        self.parent[y] = x
        self.rank[x] += self.rank[x] == self.rank[y]


def cluster(mask):
    forest = UnionFind(n_records)
    for x, y in zip(cand.rid_x.values[mask], cand.rid_y.values[mask]):
        forest.union(x, y)
    return np.array([forest.find(i) for i in range(n_records)])


def evaluate(labels, name, exclude=None):
    """Precision, Recall, F1 theo cặp sau bao đóng bắc cầu.

    exclude: các cặp trùng thật cần loại khỏi phép đo (ví dụ cặp đã dùng để ước lượng).
    """
    pair_df = pd.DataFrame(dict(c=labels, p=person_of))
    pred_pairs = int(
        (pair_df.groupby("c").size().pipe(lambda s: s * (s - 1) // 2)).sum()
    )
    tp = int(
        (pair_df.groupby(["c", "p"]).size().pipe(lambda s: s * (s - 1) // 2)).sum()
    )
    n_true = true_pairs
    if exclude is not None:  # mọi cặp bị loại đều là cặp trùng thật
        joined = int(
            (labels[exclude.rid_x.values] == labels[exclude.rid_y.values]).sum()
        )
        pred_pairs, tp, n_true = pred_pairs - joined, tp - joined, n_true - len(exclude)
    precision = tp / pred_pairs if pred_pairs else 0
    recall = tp / n_true
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return dict(
        method=name,
        pred_pairs=pred_pairs,
        tp=tp,
        fp=pred_pairs - tp,
        fn=n_true - tp,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        n_profiles=int(pair_df.c.nunique()),
    )


results = []
# BL1: so khớp tuyệt đối SĐT đầy đủ hoặc email
bl1_mask = (gamma.phone_full == 1) | (gamma.email == 1)
results.append(evaluate(cluster(bl1_mask.values), "BL1 - So khớp tuyệt đối SĐT/Email"))
# BL2: luật mờ cố định
bl2_mask = (
    bl1_mask
    | ((gamma.phone_last2 == 1) & (cand.jw_name >= 0.92) & (cand.lev_addr >= 0.80))
    | ((cand.lev_addr >= 0.90) & (cand.jw_name >= 0.85) & (gamma.phone_last2 == 1))
)
results.append(
    evaluate(cluster(bl2_mask.values), "BL2 - Luật mờ cố định (Rule-based fuzzy)")
)
auto = (cand.decision == "MATCH").values
labels_auto = cluster(auto)
results.append(evaluate(labels_auto, "Đề xuất - Chỉ gộp tự động (S >= 0,86)"))
review = (cand.decision == "REVIEW").values
# mô phỏng nhân viên duyệt đúng các cặp thuộc vùng REVIEW
final_mask = auto | (review & cand.is_match.values)
labels_final = cluster(final_mask)
results.append(evaluate(labels_final, "Đề xuất - Gộp tự động + duyệt thủ công"))
for r in results:
    print(r)
# Đánh giá không rò rỉ: loại 1.500 cặp đã dùng để ước lượng m_k khỏi phép đo
# (chỉ áp dụng cho tập chính D1, nơi tham số được ước lượng)
results_holdout = None
if not WEIGHTS_IN:
    results_holdout = [
        evaluate(labels_auto, "Đề xuất - Chỉ gộp tự động", exclude=labeled),
        evaluate(
            labels_final, "Đề xuất - Gộp tự động + duyệt thủ công", exclude=labeled
        ),
    ]
    for r in results_holdout:
        print("[holdout]", r)
print(f"[eval] {time.time() - t_start:.0f}s")

# Độ nhạy của ước lượng m: so với m ước lượng trên TOÀN BỘ cặp trùng thật (kể cả cặp
# nằm ngoài tập ứng viên), nhằm đo sai lệch do chọn mẫu qua khóa phân khối
m_sensitivity = None
if not WEIGHTS_IN:
    grp = records.groupby("person_id").rid.apply(list)
    all_true = np.array(
        [
            (a, b)
            for rids in grp
            if len(rids) > 1
            for i, a in enumerate(rids)
            for b in rids[i + 1 :]
        ]
    )
    gamma_true, _, _ = compare(all_true[:, 0], all_true[:, 1])
    alt_weights = {}
    m_compare = {}
    for feature in FS_FEATURES:
        levels = sorted(weights[feature])
        g_m = gamma_true[feature]
        alt_weights[feature] = {}
        for level in levels:
            m_all = ((g_m == level).sum() + 0.5) / (
                (g_m != -1).sum() + 0.5 * len(levels)
            )
            u_k = weights[feature][level]["u"]
            alt_weights[feature][level] = float(np.log2(m_all / u_k))
            m_compare[f"{feature}={level}"] = dict(
                m_labeled=weights[feature][level]["m"],
                m_all_true=round(float(m_all), 5),
            )
    alt_w = np.zeros(len(cand))
    for feature, lw in alt_weights.items():
        values = gamma[feature].values
        alt_w += np.select([values == lv for lv in lw], [lw[lv] for lv in lw], 0.0)
    alt_s = 1 / (1 + (1 - LAMBDA) / LAMBDA * np.power(2.0, -alt_w))
    alt_auto = (alt_s >= T_UPPER) & cand.strong.values
    m_sensitivity = dict(
        n_true_pairs_used=int(len(all_true)),
        m=m_compare,
        auto=evaluate(cluster(alt_auto), "m tren toan bo cap trung - tu dong"),
    )
    print("[m-sens]", m_sensitivity["auto"])

# ---------- 7. Golden Record (survivorship) ----------
records["golden_id"] = pd.factorize(labels_final)[0] + 1


def most_common(values):
    values = values[values != ""]
    return values.mode().iat[0] if len(values) else ""


CHANNEL_RANK = {"POS": 0, "FANPAGE": 1, "SHOPEE": 2, "TIKTOK": 3}
records["name_quality"] = records["name"].map(
    lambda s: sum(1 for c in to_nfc(s) if ord(c) > 127)
    + 3 * (len(s.split()) >= 3)
    - 10 * bool(re.search(r"\d|[^\w\s\.]", s))
)
# Địa chỉ của Golden Record: lấy từ bản ghi có đơn hoàn tất gần nhất (địa chỉ giao
# hàng mới nhất), hòa thì ưu tiên địa chỉ đầy đủ hơn (số nhà, đường, phường, tỉnh, dấu)
last_order = {}
for channel in CHANNEL_RANK:
    orders_ch = pd.read_csv(
        f"{BRONZE_DIR}/{channel.lower()}_orders.csv",
        usecols=["record_id", "order_date", "status"],
        dtype=str,
    )
    orders_ch = orders_ch[orders_ch.status == "COMPLETED"]
    for rec_id, day in orders_ch.groupby("record_id").order_date.max().items():
        last_order[(channel, rec_id)] = day
records["last_order"] = [
    last_order.get((c, str(r)), "") for c, r in zip(records.channel, records.src_id)
]
records["addr_completeness"] = (
    (records.house != "").astype(int)
    + (records.street != "").astype(int)
    + records.addr_n.str.contains(r"\bp\b", regex=True).astype(int)
    + (records.prov_match != "").astype(int)
    + records.address.map(lambda s: any(ord(c) > 127 for c in s)).astype(int)
)
address_pick = (
    records[records.address != ""]
    .sort_values(
        ["golden_id", "last_order", "addr_completeness"], ascending=[True, False, False]
    )
    .groupby("golden_id")
    .address.first()
)
golden = (
    records.sort_values(["golden_id", "name_quality"], ascending=[True, False])
    .groupby("golden_id")
    .agg(
        full_name=("name", "first"),
        phone=("phone_full", most_common),
        email=("email_n", most_common),
        province=("prov_match", most_common),
        n_source_records=("rid", "size"),
        channels=("channel", lambda s: ",".join(sorted(set(s), key=CHANNEL_RANK.get))),
        member_type=("member_type", lambda s: "SI" if "SI" in set(s) else "N/A"),
    )
)
golden["address"] = address_pick.reindex(golden.index).fillna("")
golden["n_channels"] = golden.channels.str.count(",") + 1
identity_map = records[["rid", "channel", "src_id", "golden_id"]]
identity_map.to_parquet(f"{SILVER_DIR}/identity_map.parquet")
golden.to_parquet(f"{SILVER_DIR}/golden_record.parquet")
records.drop(columns=["person_id"]).to_parquet(
    f"{SILVER_DIR}/customer_source_clean.parquet"
)

# ---------- 8. Thống kê báo cáo ----------
profiling = {}
for channel, group in records.groupby("channel"):
    profiling[channel] = dict(
        records=len(group),
        name_no_diacritic=round(
            float((group.name.map(lambda s: strip_accents(s) == s)).mean()), 4
        ),
        phone_missing=round(float((group.phone_last2 == "").mean()), 4),
        phone_masked=round(
            float(((group.phone_full == "") & (group.phone_last2 != "")).mean()), 4
        ),
        email_missing=round(float((group.email_n == "").mean()), 4),
        address_missing=round(float((group.address == "").mean()), 4),
        nfd_encoded=round(
            float(
                (group.name.map(lambda s: unicodedata.normalize("NFC", s) != s)).mean()
            ),
            4,
        ),
        intra_dup=round(float(1 - group.person_id.nunique() / len(group)), 4),
    )
overall = dict(
    email_missing_all=round(float((records.email_n == "").mean()), 4),
    address_missing_all=round(float((records.address == "").mean()), 4),
)
s_by_class = cand.groupby(cand.is_match).S.describe().round(4).to_dict()
pair_channels = cand.assign(
    chx=records.channel.values[cand.rid_x], chy=records.channel.values[cand.rid_y]
)
pair_channels["pair"] = [
    " - ".join(sorted([x, y], key=CHANNEL_RANK.get))
    for x, y in zip(pair_channels.chx, pair_channels.chy)
]
found_by_pair = (
    pair_channels[pair_channels.is_match]
    .groupby("pair")
    .apply(lambda d: pd.Series(dict(true=len(d), found=int(final_mask[d.index].sum()))))
    .reset_index()
)
out = dict(
    config=dict(
        prov_match=PROV_MATCH, phone_model=PHONE_MODEL, phone_floor=PHONE_FLOOR
    ),
    review_floor_added=floor_added,
    m_sensitivity=m_sensitivity,
    lambda_prior=LAMBDA,
    n_records=n_records,
    blocking=dict(
        full_pairs=full_pairs,
        candidate_pairs=len(cand),
        RR=RR,
        pair_completeness=float(PC),
        per_key=blk_stats,
        true_pairs=true_pairs,
    ),
    weights=weights,
    decisions=cand.decision.value_counts().to_dict(),
    review_pairs=int(review.sum()),
    review_true_match=int((review & cand.is_match.values).sum()),
    results=results,
    results_excl_labeled=results_holdout,
    profiling=profiling,
    overall=overall,
    S_by_class=s_by_class,
    golden_records=int(len(golden)),
    true_persons=int(records.person_id.nunique()),
    multichannel_profiles=int((golden.n_channels >= 2).sum()),
    channel_count_dist=golden.n_channels.value_counts().sort_index().to_dict(),
    pairs_by_channel=found_by_pair.to_dict("records"),
    runtime_s=round(time.time() - t_start),
)
json.dump(
    out,
    open(f"{DATA}/er_results.json", "w"),
    indent=1,
    ensure_ascii=False,
    default=lambda o: int(o) if isinstance(o, np.integer) else float(o),
)
summary_keys = [
    "blocking",
    "decisions",
    "golden_records",
    "true_persons",
    "multichannel_profiles",
    "channel_count_dist",
]
print(json.dumps({k: out[k] for k in summary_keys}, indent=1, default=str))
