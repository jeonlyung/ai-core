"""사용자 확인 · 권한(지식베이스/도구/워크플로우) · 개인정보 비식별화.

RAG 제품에 권한 필터가 없다는 전제를 기본값으로 둔다. 그래서
  · 검색 전  : 사용자가 볼 수 있는 지식베이스만 골라 제품에 지정해 호출(pre-filter)
  · 검색 후  : 돌아온 조각의 소속을 한 번 더 확인(post-filter)
개인정보도 두 겹이다.
  · 모델에 넣기 전 : 토큰으로 치환 (프롬프트·외부 제품·로그 오염 방지)
  · 사용자에게 주기 전 : 토큰과 새로 샌 값을 모두 별표로
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.parse import urlsplit

import yaml

from .config import settings


@dataclass
class User:
    id: str
    name: str
    dept: str
    role: str
    kbs: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    workflows: list[str] = field(default_factory=list)

    def may_use_tool(self, name: str) -> bool:
        return "*" in self.tools or name in self.tools

    def may_run(self, workflow: str) -> bool:
        return "*" in self.workflows or workflow in self.workflows


class AuthError(Exception):
    pass


class PermissionError_(Exception):
    pass


@lru_cache
def _users_file() -> dict:
    return yaml.safe_load(settings.users_file.read_text(encoding="utf-8"))


def _make_user(uid: str, name: str, dept: str, role: str) -> User:
    raw = _users_file()
    r = raw["roles"][role]
    kbs = list(raw.get("all_kbs", [])) if "*" in r["kbs"] else list(r["kbs"])
    return User(id=uid, name=name, dept=dept, role=role,
                kbs=kbs, tools=list(r["tools"]), workflows=list(r["workflows"]))


def _url_parts(url: str) -> tuple[str, str, int | None, str]:
    p = urlsplit(url.strip())
    return p.scheme.lower(), (p.hostname or "").lower().rstrip("."), p.port, p.path or "/"


def url_allowed(url: str, allowlist: list[str] | None = None) -> bool:
    """밖으로 부르는 주소가 허용 목록 안인지. 글자 앞부분이 아니라 주소를 풀어서 비교한다.

    · 스킴(http/https)과 호스트가 정확히 같아야 한다  (http://localhost.evil.com, http://localhost@evil.com 차단)
    · 허용 항목에 포트가 있으면 포트도 같아야 하고, 없으면 그 호스트의 어느 포트든 된다
    · 허용 항목에 경로가 있으면 그 경로 아래만 된다  (https://api.x.com/v1 → /v1/... 만, /v10 은 안 됨)
    """
    try:
        scheme, host, port, path = _url_parts(url)
    except ValueError:  # 포트가 숫자가 아님 등
        return False
    if scheme not in ("http", "https") or not host:
        return False
    # /v1/../admin 처럼 경로를 거슬러 허용 경로 밖으로 나가는 것 차단 (%2e 로 감춘 것 포함)
    if any(seg in (".", "..") for seg in path.split("/")) or "%2e" in path.lower():
        return False
    for item in settings.http_allowlist if allowlist is None else allowlist:
        try:
            a_scheme, a_host, a_port, a_path = _url_parts(item)
        except ValueError:
            continue
        if (scheme, host) != (a_scheme, a_host) or (a_port is not None and port != a_port):
            continue
        base = a_path.rstrip("/")
        if not base or path == base or path.startswith(base + "/"):
            return True
    return False


def roles() -> list[str]:
    return list(_users_file()["roles"])


def kb_catalog() -> list[dict]:
    """users.yaml 에 등록된 지식베이스: 설명과 검색할 수 있는 역할"""
    raw = _users_file()
    info = raw.get("kb_info") or {}
    out = []
    for kb in dict.fromkeys([*raw.get("all_kbs", []), *info]):
        who = [name for name, r in raw["roles"].items() if "*" in r["kbs"] or kb in r["kbs"]]
        out.append({"kb": kb, "desc": info.get(kb, ""), "roles": who})
    return out


@lru_cache
def _all_users() -> list[tuple[str | None, User]]:
    """(토큰, 사용자) 목록. 토큰은 users.yaml 이 아니라 token_env 가 가리키는 환경변수에서 읽는다.

    환경변수가 비어 있으면 토큰은 None → 그 계정으로는 로그인할 수 없다 (실수로 빈 토큰이 통하지 않게).
    """
    out: list[tuple[str | None, User]] = []
    for u in _users_file()["users"]:
        token = (os.environ.get(u["token_env"]) or "").strip() or None
        out.append((token, _make_user(u["id"], u["name"], u["dept"], u["role"])))
    return out


@lru_cache
def _user_table() -> dict[str, User]:
    """토큰 → 사용자 (토큰이 설정된 계정만)"""
    return {t: u for t, u in _all_users() if t}


def users_by_id() -> dict[str, User]:
    """사용자 ID → 사용자 (토큰 설정과 무관. 품질 측정 스크립트용)"""
    return {u.id: u for _, u in _all_users()}


def authenticate(authorization: str | None) -> User:
    """Authorization: Bearer <토큰>.

    auth_mode
      token : users.yaml 계정 토큰 (서버 간 연계·개발)
      jwt   : SSO 가 발급한 JWT 만 (서명·만료·발급자·대상 검증 후 역할 매핑)
      both  : 둘 다 받는다 (SSO 사용자 + 연계 시스템 토큰)
    """
    if not authorization:
        raise AuthError("Authorization 헤더가 없습니다")
    token = authorization.removeprefix("Bearer ").strip()
    mode = settings.auth_mode
    if mode in ("token", "both"):
        user = _user_table().get(token)
        if user is not None:
            return user
    if mode in ("jwt", "both") and token.count(".") == 2:
        return _from_jwt(token)
    raise AuthError("알 수 없는 토큰입니다")


def _from_jwt(token: str) -> User:
    import jwt  # PyJWT

    try:
        alg = jwt.get_unverified_header(token).get("alg", "")
    except jwt.PyJWTError as e:
        raise AuthError("JWT 형식이 아닙니다") from e
    if alg not in settings.jwt_algorithms or alg == "none":
        raise AuthError(f"허용하지 않은 서명 방식입니다: {alg}")
    key = settings.jwt_secret if alg.startswith("HS") else settings.jwt_public_key
    if not key:
        raise AuthError("SSO 검증 키가 설정되지 않았습니다")
    opts = {"require": ["exp", "sub"]}
    try:
        claims = jwt.decode(
            token, key, algorithms=[alg], options=opts,
            issuer=settings.jwt_issuer or None, audience=settings.jwt_audience or None,
            leeway=30,
        )
    except jwt.ExpiredSignatureError as e:
        raise AuthError("토큰이 만료되었습니다") from e
    except jwt.PyJWTError as e:
        raise AuthError(f"토큰 검증 실패: {type(e).__name__}") from e

    raw_roles = claims.get(settings.jwt_role_claim)
    candidates = [raw_roles] if isinstance(raw_roles, str) else list(raw_roles or [])
    known = roles()
    role = next((settings.jwt_role_map.get(c, c) for c in candidates
                 if settings.jwt_role_map.get(c, c) in known), None)
    if role is None:
        raise AuthError("AI 서비스 사용 권한(역할)이 없는 사용자입니다")
    return _make_user(str(claims["sub"]), str(claims.get("name") or claims["sub"]),
                      str(claims.get("dept") or ""), role)


def allowed_kbs(user: User) -> list[str]:
    return list(user.kbs)


# --------------------------------------------------------------------------
# 개인정보 비식별화 / 마스킹
# --------------------------------------------------------------------------

# 순서가 중요하다. 좁은 패턴을 먼저 두지 않으면 넓은 계좌번호 패턴이
# 휴대폰·사업자번호까지 먹어 버린다 (010-1234-5678 → ACCOUNT 로 오인).
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("RRN", re.compile(r"\b\d{6}\s*[-–]\s*[1-4]\d{6}\b")),  # 주민등록번호
    ("CARD", re.compile(r"\b(?:\d{4}[- ]){3}\d{4}\b")),
    ("PHONE", re.compile(r"\b01[016789][- ]?\d{3,4}[- ]?\d{4}\b")),
    ("BIZNO", re.compile(r"\b\d{3}-\d{2}-\d{5}\b")),
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b")),
    ("ACCOUNT", re.compile(r"\b\d{2,6}-\d{2,6}-\d{2,8}\b")),  # 가장 넓어서 맨 뒤
]

_TOKEN_RE = re.compile(r"\[\[PII:(?P<kind>[A-Z]+):(?P<n>\d+)\]\]")

_MASK_SHAPE = {
    "RRN": "******-*******",
    "CARD": "****-****-****-****",
    "ACCOUNT": "***-***-******",
    "BIZNO": "***-**-*****",
    "PHONE": "010-****-****",
    "EMAIL": "****@****",
}


@dataclass
class Deidentified:
    text: str
    kinds: list[str]
    mapping: dict[str, str]  # 토큰 -> 원문. 서버 메모리 안에서만 산다


def deidentify(text: str) -> Deidentified:
    if not settings.masking_enabled:
        return Deidentified(text, [], {})
    mapping: dict[str, str] = {}
    kinds: list[str] = []
    counter: dict[str, int] = {}

    def repl(kind: str):
        def _inner(m: re.Match[str]) -> str:
            counter[kind] = counter.get(kind, 0) + 1
            tok = f"[[PII:{kind}:{counter[kind]}]]"
            mapping[tok] = m.group(0)
            if kind not in kinds:
                kinds.append(kind)
            return tok

        return _inner

    out = text
    for kind, pat in PII_PATTERNS:
        out = pat.sub(repl(kind), out)
    return Deidentified(out, kinds, mapping)


def mask_output(text: str) -> tuple[str, list[str]]:
    if not settings.masking_enabled:
        return text, []
    kinds: list[str] = []

    def tok_repl(m: re.Match[str]) -> str:
        kind = m.group("kind")
        if kind not in kinds:
            kinds.append(kind)
        return _MASK_SHAPE.get(kind, "****")

    out = _TOKEN_RE.sub(tok_repl, text)
    for kind, pat in PII_PATTERNS:
        if pat.search(out):
            if kind not in kinds:
                kinds.append(kind)
            out = pat.sub(_MASK_SHAPE.get(kind, "****"), out)
    return out, kinds


def enforce_kb(chunks: list, user_kbs: list[str]) -> tuple[list, int]:
    kept = [c for c in chunks if c.kb in user_kbs]
    return kept, len(chunks) - len(kept)
