"""테스트 전용 환경. app 을 import 하기 전에 실행된다.

· 로컬 value.env 를 읽지 않게 한다 (개발자 PC 설정에 따라 결과가 달라지지 않도록)
· 토큰은 테스트용 고정값을 넣는다. 실제 토큰은 저장소 밖 value.env 에만 있다.
"""

import os

os.environ["AICORE_SECRETS_FILE"] = os.path.join(os.path.dirname(__file__), "_no_secrets_file")
# 기존 테스트는 샘플 사내 규정 문서 기준. 댕댕이월드 문서(data/docs)는 test_chatbot 에서 따로 본다
os.environ["AICORE_DOCS_DIR"] = os.path.join(os.path.dirname(__file__), "..", "data", "samples", "docs")
os.environ.update({
    "AICORE_LLM_MODE": "mock",
    "AICORE_RAG_MODE": "mock",
    "AICORE_TOKEN_VIEWER": "viewer-token",
    "AICORE_TOKEN_MEMBER": "member-token",
    "AICORE_TOKEN_ANALYST": "analyst-token",
    "AICORE_TOKEN_ADMIN": "admin-token",
    "AI_CORE_API_KEY": "dangdang-service-token",
})

# 테스트는 실행할 때만 임시 스키마(ai_test_<무작위>)를 만들어 쓰고, 끝나면 지운다.
# 운영 스키마 ai 는 읽지도 쓰지도 않는다 (테스트는 시작할 때 테이블이 비어 있다고 가정하기 때문).
#   계정:     mysql://aicore@127.0.0.1:3306  (aicore 는 ai_test_% 이름의 스키마를 만들고 지울 권한이 있다)
#   비밀번호: AICORE_TEST_DB_PASSWORD  (없으면 value.env 의 AICORE_DB_PASSWORD 한 줄만 읽는다)
import uuid
from pathlib import Path

import pytest
from dotenv import dotenv_values

_host = os.environ.get("AICORE_TEST_DB_HOST", "127.0.0.1")
_pw = os.environ.get("AICORE_TEST_DB_PASSWORD") or (
    dotenv_values(Path(__file__).resolve().parents[2] / "value.env").get("AICORE_DB_PASSWORD") or "")
_schema = f"ai_test_{uuid.uuid4().hex[:8]}"
assert _schema.startswith("ai_test_")


def _admin_conn():
    import pymysql

    return pymysql.connect(host=_host, port=3306, user="aicore", password=_pw, charset="utf8mb4",
                           autocommit=True, connect_timeout=5)


try:
    _c = _admin_conn()
    with _c.cursor() as cur:
        # 예전 실행이 비정상 종료되며 남긴 임시 스키마 정리 (이름이 ai_test_ 로 시작하는 것만)
        cur.execute("SHOW DATABASES LIKE 'ai\\_test\\_%'")
        for (old,) in cur.fetchall():
            if old.startswith("ai_test_"):
                cur.execute(f"DROP DATABASE IF EXISTS `{old}`")
        cur.execute(f"CREATE DATABASE `{_schema}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
    _c.close()
except Exception as e:  # noqa: BLE001
    pytest.exit(f"테스트 DB 를 준비하지 못했습니다: {type(e).__name__}: {e}\n"
                "MariaDB 가 켜져 있고 aicore 계정에 ai_test_% 스키마 권한이 있는지 확인하세요.", 2)
os.environ["AICORE_DB_URL"] = f"mysql://aicore@{_host}:3306/{_schema}"
os.environ["AICORE_DB_PASSWORD"] = _pw


def pytest_sessionfinish(session, exitstatus):
    """테스트가 끝나면 임시 스키마를 지운다."""
    if _schema.startswith("ai_test_"):
        try:
            c = _admin_conn()
            with c.cursor() as cur:
                cur.execute(f"DROP DATABASE IF EXISTS `{_schema}`")
            c.close()
        except Exception:  # noqa: BLE001  다음 실행 때 위의 정리 단계가 지운다
            pass
