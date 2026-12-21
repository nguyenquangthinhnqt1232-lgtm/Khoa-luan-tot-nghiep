#!/usr/bin/env bash
# Tạo (lại) CSDL PostgreSQL "kairo" và chạy DDL. Cần PostgreSQL 16 và quyền superuser.
# Kết nối theo các biến chuẩn của psql: PGHOST, PGPORT, PGUSER, PGPASSWORD.
# CẢNH BÁO: lệnh này XÓA CSDL kairo và bốn vai trò kairo_* nếu đã có.
set -e
cd "$(dirname "$0")/.."
psql -v ON_ERROR_STOP=1 -q -d postgres \
  -c "DROP DATABASE IF EXISTS kairo" \
  -c "DROP ROLE IF EXISTS kairo_etl" -c "DROP ROLE IF EXISTS kairo_analyst" \
  -c "DROP ROLE IF EXISTS kairo_marketing" -c "DROP ROLE IF EXISTS kairo_reviewer" \
  -c "CREATE DATABASE kairo"
psql -v ON_ERROR_STOP=1 -q -d kairo -f src/05_star_schema_ddl.sql
echo "Đã tạo CSDL kairo. Tiếp theo: python src/12_load_postgres.py (tự tạo các VIEW ở 13_views.sql)"
