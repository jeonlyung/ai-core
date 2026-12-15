#!/usr/bin/env bash
# 개발용 실행 스크립트
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
# DB: 기본은 로컬 MariaDB 의 스키마 ai (k8s 의 ai-core 와 같은 데이터, AICORE_DB_URL 로 바꿀 수 있음). 비밀번호는 value.env 의 AICORE_DB_PASSWORD
exec .venv/bin/python -m uvicorn app.main:app --reload --port "${PORT:-8010}"
