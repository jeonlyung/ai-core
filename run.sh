#!/usr/bin/env bash
# 개발용 실행 스크립트
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
exec .venv/bin/python -m uvicorn app.main:app --reload --port "${PORT:-8000}"
