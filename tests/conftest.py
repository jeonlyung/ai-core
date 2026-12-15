"""테스트 전용 환경. app 을 import 하기 전에 실행된다.

· 로컬 value.env 를 읽지 않게 한다 (개발자 PC 설정에 따라 결과가 달라지지 않도록)
· 토큰은 테스트용 고정값을 넣는다. 실제 토큰은 저장소 밖 value.env 에만 있다.
"""

import os
import tempfile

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

# 테스트는 저장소의 var/aicore.sqlite 가 아니라 매번 새 임시 DB 를 쓴다 (관리자 변경이 개발 DB 에 남지 않게)
os.environ["AICORE_DB_PATH"] = os.path.join(tempfile.mkdtemp(prefix="aicore-test-"), "aicore.sqlite")
os.environ["AICORE_DB_URL"] = ""
# MySQL/MariaDB 로도 같은 테스트를 돌리고 싶을 때 (비어 있는 시험용 스키마를 줄 것):
#   AICORE_TEST_DB_URL=mysql://user@127.0.0.1:3306/ai_test AICORE_TEST_DB_PASSWORD=... pytest
if os.environ.get("AICORE_TEST_DB_URL"):
    os.environ["AICORE_DB_URL"] = os.environ["AICORE_TEST_DB_URL"]
    os.environ["AICORE_DB_PASSWORD"] = os.environ.get("AICORE_TEST_DB_PASSWORD", "")
