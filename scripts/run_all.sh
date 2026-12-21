#!/usr/bin/env bash
# Chạy lại toàn bộ thực nghiệm Python trên tập chính D1 và hai tập kiểm định D2, D3.
# Chạy từ thư mục gốc của repo:  bash scripts/run_all.sh
set -e
cd "$(dirname "$0")/.."
export DATA_ROOT=./data

echo "== D1: tập chính (SEED=2026, nhiễu cơ sở) =="
SEED=2026 python src/01_generate_data.py
python src/02_etl_entity_resolution.py
python src/03_rfmcv_clustering.py
python src/04_figures.py
python src/07_robustness.py
python src/08_robustness_figure.py
python src/09_stability.py
python src/10_ch4_stats.py
python src/06_ch4_figures.py
python src/11_consent.py

echo "== D2: kiểm định độc lập (SEED=2027), dùng nguyên trọng số của D1 =="
SEED=2027 DATA_ROOT=./data_d2 python src/01_generate_data.py
DATA_ROOT=./data_d2 WEIGHTS_IN=./data/er_results.json python src/02_etl_entity_resolution.py
DATA_ROOT=./data_d2 python src/03_rfmcv_clustering.py

echo "== D3: kiểm định nhiễu cao (SEED=2028, NOISE=hard) =="
SEED=2028 NOISE=hard DATA_ROOT=./data_d3 python src/01_generate_data.py
DATA_ROOT=./data_d3 WEIGHTS_IN=./data/er_results.json python src/02_etl_entity_resolution.py

echo "Xong. Kết quả JSON trong data/, data_d2/, data_d3/; hình trong figures/."
