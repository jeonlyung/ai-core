"""예측 모델(ML) 연계.

ai-core 는 모델을 학습하지 않는다. 데이터·ML 팀이 만든 모델(사내 ML 서빙 서버)을
  · 등록부에 이름·버전·입력 항목(Feature)·주소로 등록하고
  · 입력값을 검사해 호출하고 (워크플로우 tool 스텝 `ml_predict`, API `/v1/ml/{model}/predict`)
  · 호출 이력과, 나중에 들어온 실제값으로 버전별 정확도(MAE)를 추적한다.
적용 버전은 콘솔에서 바꾸며(재배포 없음) 변경 이력이 남는다.

배포 기본값: app/ml_models.yaml · 관리자가 등록한 모델/버전: DB(ml_model, ml_version)
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from typing import Any

import httpx
import yaml

from . import store
from .config import ROOT, settings

MODELS_FILE = ROOT / "app" / "ml_models.yaml"
FEATURE_TYPES = ("number", "bool", "string", "category")
_NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
_VER = re.compile(r"^[A-Za-z0-9_.-]{1,30}$")


class MLError(ValueError):
    pass


# --------------------------------------------------------------------------
# 내장 예시 모델
# --------------------------------------------------------------------------


def recovery_rate_demo(f: dict[str, Any]) -> dict[str, Any]:
    """예시 산식 — 실제 회수율 모델이 아니다. 화면·흐름 확인용."""
    factors: list[tuple[str, float]] = []
    score = 70.0
    od = -min(f["overdue_days"] / 30 * 2.5, 35)
    factors.append(("연체일수", od))
    annual = f["monthly_income"] * 12
    dti = f["debt_total"] / annual if annual > 0 else 10.0
    d = -min(dti * 8, 30)
    factors.append(("소득 대비 채무", d))
    a = min((f.get("assets") or 0) / max(f["debt_total"], 1) * 15, 15)
    factors.append(("보유재산", a))
    e = 8.0 if f.get("employed") else -5.0
    factors.append(("재직 여부", e))
    g = -4.0 if f["age"] >= 65 else 0.0
    if g:
        factors.append(("고령", g))
    score += sum(v for _, v in factors)
    pred = round(max(0.0, min(100.0, score)), 1)
    return {"prediction": pred,
            "factors": [{"name": n, "effect": round(v, 1)} for n, v in sorted(factors, key=lambda x: x[1])]}


BUILTINS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "recovery_rate_demo": recovery_rate_demo,
}


# --------------------------------------------------------------------------
# 등록부
# --------------------------------------------------------------------------


def _check_version_body(b: dict) -> dict:
    kind = b.get("kind")
    if kind == "builtin":
        if b.get("handler") not in BUILTINS:
            raise MLError(f"없는 내장 모델: {b.get('handler')} (있는 것: {', '.join(BUILTINS)})")
        return {"kind": "builtin", "handler": b["handler"], "note": str(b.get("note", ""))}
    if kind == "http":
        url = str(b.get("endpoint", "")).strip()
        if not url.startswith(("http://", "https://")):
            raise MLError("endpoint 는 http(s) 주소")
        if not any(url.startswith(p) for p in settings.http_allowlist):
            raise MLError(f"허용 목록(http_allowlist)에 없는 주소입니다: {url}")
        return {"kind": "http", "endpoint": url, "note": str(b.get("note", ""))}
    raise MLError("kind 는 builtin 또는 http")


def _check_model_body(b: dict) -> dict:
    feats = b.get("features") or []
    if not feats:
        raise MLError("features 가 하나 이상 필요합니다")
    seen = set()
    out = []
    for f in feats:
        if not isinstance(f, dict) or not _NAME.match(str(f.get("name", ""))):
            raise MLError(f"feature name 은 영문 소문자·숫자·_ : {f}")
        if f["name"] in seen:
            raise MLError(f"중복 feature: {f['name']}")
        if f.get("type", "number") not in FEATURE_TYPES:
            raise MLError(f"feature type 은 {FEATURE_TYPES} 중 하나")
        seen.add(f["name"])
        out.append({"type": "number", "required": True, **f})
    return {"description": str(b.get("description", "")), "task": str(b.get("task", "regression")),
            "output": b.get("output") or {"name": "prediction"}, "features": out}


class Registry:
    def __init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        raw = yaml.safe_load(MODELS_FILE.read_text(encoding="utf-8")) if MODELS_FILE.is_file() else {}
        self.models: dict[str, dict] = {}
        for name, m in (raw.get("models") or {}).items():
            body = _check_model_body(m)
            body["versions"] = {v: {**_check_version_body(vb), "source": "base"}
                                for v, vb in (m.get("versions") or {}).items()}
            body["default_active"] = m.get("active") or next(iter(body["versions"]), None)
            body["source"] = "base"
            self.models[name] = body
        for row in store.ml_models_db():
            if row["name"] in self.models:
                continue
            try:
                body = _check_model_body(row["body"])
            except MLError:
                continue
            body.update(versions={}, default_active=None, source="admin")
            self.models[row["name"]] = body
        for row in store.ml_versions_db():
            m = self.models.get(row["name"])
            if m is None or row["version"] in m["versions"]:
                continue
            m["versions"][row["version"]] = {**row["body"], "source": "admin",
                                             "created_by": row["created_by"], "created_at": row["created_at"]}

    def names(self) -> list[str]:
        return sorted(self.models)

    def get(self, name: str) -> dict:
        if name not in self.models:
            raise KeyError(name)
        return self.models[name]

    def active(self, name: str) -> str | None:
        m = self.get(name)
        v = store.get_override(f"ml.active.{name}")
        return v if v in m["versions"] else m["default_active"]

    def info(self) -> list[dict]:
        out = []
        for name in self.names():
            m = self.models[name]
            out.append({"name": name, "description": m["description"], "task": m["task"],
                        "output": m["output"], "features": m["features"], "source": m["source"],
                        "active": self.active(name), "default_active": m["default_active"],
                        "versions": [{"version": v, **b} for v, b in m["versions"].items()]})
        return out

    # ---- 관리자 변경 ----------------------------------------------------

    def create_model(self, name: str, body: dict, user_id: str) -> dict:
        if not _NAME.match(name):
            raise MLError("모델 이름은 영문 소문자로 시작, 소문자·숫자·_")
        if name in self.models:
            raise MLError(f"이미 있는 모델: {name}")
        clean = _check_model_body(body)
        store.add_ml_model(name, clean, user_id)
        store.log_change(user_id, "ml", name, "create_model", {"features": [f["name"] for f in clean["features"]]})
        self.reload()
        return self.get(name)

    def add_version(self, name: str, version: str, body: dict, user_id: str) -> dict:
        m = self.get(name)
        if not _VER.match(version):
            raise MLError("버전은 영문·숫자·-_. 1~30자")
        if version in m["versions"]:
            raise MLError(f"이미 있는 버전: {version}")
        clean = _check_version_body(body)
        store.add_ml_version(name, version, clean, user_id)
        store.log_change(user_id, "ml", name, "add_version", {"version": version, **clean})
        self.reload()
        return {"name": name, "version": version, **clean}

    def set_active(self, name: str, version: str, user_id: str) -> str | None:
        m = self.get(name)
        if version not in m["versions"]:
            raise KeyError(version)
        before = self.active(name)
        store.set_override(f"ml.active.{name}", None if version == m["default_active"] else version, user_id)
        store.log_change(user_id, "ml", name, "activate", {"from": before, "to": version})
        return before

    # ---- 예측 ----------------------------------------------------------

    def validate(self, name: str, features: dict[str, Any]) -> dict[str, Any]:
        m = self.get(name)
        out: dict[str, Any] = {}
        errors: list[str] = []
        for f in m["features"]:
            key, raw = f["name"], features.get(f["name"])
            if raw is None or raw == "":
                if f.get("required", True):
                    errors.append(f"{key}({f.get('label', key)}) 값이 없습니다")
                elif "default" in f:
                    out[key] = f["default"]
                continue
            try:
                out[key] = _coerce(f, raw)
            except ValueError as e:
                errors.append(f"{key}: {e}")
        if errors:
            raise MLError("; ".join(errors))
        return out

    async def predict(self, name: str, features: dict[str, Any], *, user_id: str,
                      request_id: str = "", version: str | None = None) -> dict[str, Any]:
        m = self.get(name)
        ver = version or self.active(name)
        if ver not in m["versions"]:
            raise KeyError(f"{name}/{ver}")
        clean = self.validate(name, features)
        vb = m["versions"][ver]
        t0 = time.perf_counter()
        try:
            if vb["kind"] == "builtin":
                res = BUILTINS[vb["handler"]](clean)
            else:
                res = await _call_http(vb["endpoint"], name, ver, clean)
            pred = res.get("prediction")
            if not isinstance(pred, (int, float)) or isinstance(pred, bool) or not math.isfinite(pred):
                raise MLError(f"모델 응답에 숫자 prediction 이 없습니다: {str(res)[:200]}")
            ok, err = True, ""
        except Exception as e:  # noqa: BLE001
            res, pred, ok, err = {}, None, False, f"{type(e).__name__}: {e}"[:300]
        ms = round((time.perf_counter() - t0) * 1000, 1)
        pid = store.add_prediction({"user_id": user_id, "request_id": request_id, "model": name,
                                    "version": ver, "features": clean, "output": res,
                                    "prediction": pred, "ok": ok, "error": err, "ms": ms})
        if not ok:
            raise MLError(f"예측 실패 ({name}/{ver}): {err}")
        return {"prediction_id": pid, "model": name, "version": ver, "prediction": pred,
                "unit": m["output"].get("unit", ""), "output_name": m["output"].get("name", "prediction"),
                "factors": res.get("factors") or res.get("explanation") or [],
                "label": res.get("label"), "score": res.get("score"),
                "builtin": vb["kind"] == "builtin", "ms": ms, "features": clean}


def _coerce(f: dict, raw: Any) -> Any:
    t = f.get("type", "number")
    if t == "number":
        if isinstance(raw, bool):
            raise ValueError("숫자가 아닙니다")
        try:
            v = float(str(raw).replace(",", "")) if not isinstance(raw, (int, float)) else float(raw)
        except ValueError:
            raise ValueError(f"숫자가 아닙니다: {raw}") from None
        if not math.isfinite(v):
            raise ValueError("유한한 숫자가 아닙니다")
        if "min" in f and v < f["min"]:
            raise ValueError(f"{f['min']} 이상이어야 합니다")
        if "max" in f and v > f["max"]:
            raise ValueError(f"{f['max']} 이하여야 합니다")
        return v
    if t == "bool":
        if isinstance(raw, bool):
            return raw
        s = str(raw).strip().lower()
        if s in ("true", "1", "y", "yes", "예", "재직"):
            return True
        if s in ("false", "0", "n", "no", "아니오", "미재직"):
            return False
        raise ValueError(f"참/거짓이 아닙니다: {raw}")
    if t == "category":
        if str(raw) not in [str(o) for o in f.get("options", [])]:
            raise ValueError(f"허용 값이 아닙니다: {raw}")
        return str(raw)
    return str(raw)[:500]


async def _call_http(url: str, name: str, version: str, features: dict) -> dict:
    if not any(url.startswith(p) for p in settings.http_allowlist):  # 등록 후 허용목록이 바뀐 경우
        raise MLError(f"허용 목록에 없는 주소: {url}")
    async with httpx.AsyncClient(timeout=settings.ml_timeout) as cli:
        r = await cli.post(url, json={"model": name, "version": version, "features": features})
        r.raise_for_status()
        body = r.json()
    if not isinstance(body, dict):
        raise MLError("모델 응답이 JSON 객체가 아닙니다")
    return body


def format_prediction(p: dict) -> str:
    lines = [f"{p['model']} ({p['version']}{', 예시 산식' if p['builtin'] else ''}): "
             f"{p['output_name']} = {p['prediction']}{p['unit']}"]
    for f in p.get("factors") or []:
        if isinstance(f, dict) and "name" in f:
            lines.append(f"- {f['name']}: {f.get('effect', '')}")
    return "\n".join(lines)


_registry: Registry | None = None


def get_ml() -> Registry:
    global _registry
    if _registry is None:
        _registry = Registry()
    return _registry
