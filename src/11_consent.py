"""
11_consent.py
Mô phỏng sự đồng ý nhận thông tin tiếp thị (mục đích TIEP_THI) cho từng bản ghi nguồn.
Đây là GIẢ ĐỊNH MINH HỌA để kiểm tra luồng lọc sự đồng ý, không phải số liệu thực tế:
  - POS: khách đăng ký thẻ thành viên được hỏi đồng ý trên phiếu, giả định 60% đồng ý;
  - Fanpage: hỏi đồng ý trong hội thoại, giả định 40% đồng ý;
  - Shopee, TikTok Shop: dữ liệu do sàn cung cấp để giao hàng, không có sự đồng ý
    cho kênh sở hữu của cửa hàng (0%);
  - 5% số đồng ý đã rút lại trước ngày chốt dữ liệu.
Golden Record được liên hệ qua kênh sở hữu khi có ít nhất một bản ghi POS/Fanpage còn
hiệu lực đồng ý. Kết quả: silver/consent.parquet, data/consent_stats.json
"""

import json
import os

import numpy as np
import pandas as pd

DATA = os.environ.get("DATA_ROOT", "./data")
CONSENT_RATE = {"POS": 0.60, "FANPAGE": 0.40, "SHOPEE": 0.0, "TIKTOK": 0.0}
WITHDRAW_RATE = 0.05
rng = np.random.default_rng(2026)

identity_map = pd.read_parquet(f"{DATA}/silver/identity_map.parquet")
draw = rng.random(len(identity_map))
granted = draw < identity_map.channel.map(CONSENT_RATE).values
withdrawn = granted & (rng.random(len(identity_map)) < WITHDRAW_RATE)
consent = identity_map.assign(purpose="TIEP_THI", granted=granted, withdrawn=withdrawn)[
    ["rid", "channel", "src_id", "golden_id", "purpose", "granted", "withdrawn"]
]
consent.to_parquet(f"{DATA}/silver/consent.parquet")

active = consent[consent.granted & ~consent.withdrawn]
golden_ok = set(active.golden_id)
seg = pd.read_parquet(f"{DATA}/gold/customer_segment.parquet")
seg["consent"] = seg.index.isin(golden_ok)
audiences = {
    "K1": seg.cluster == "C1",
    "K2": (seg.cluster == "C3") & (seg.n_channels == 1),
    "K3": (seg.cluster == "C3") & (seg.share_POS > 0.5),
    "K4": seg.cluster == "C4",
    "K5": seg.cluster == "C2",
    "K6": (seg.cluster == "C5") & (seg.R <= 180),
    "K7": seg.R > 180,
}
out = dict(
    assumption=dict(rates=CONSENT_RATE, withdraw_rate=WITHDRAW_RATE),
    records_granted=int(granted.sum()),
    records_withdrawn=int(withdrawn.sum()),
    golden_with_consent=len(golden_ok),
    analysis_with_consent=int(seg.consent.sum()),
    audiences={
        k: dict(total=int(m.sum()), with_consent=int((m & seg.consent).sum()))
        for k, m in audiences.items()
    },
)
json.dump(out, open(f"{DATA}/consent_stats.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
