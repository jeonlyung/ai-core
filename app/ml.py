"""예측 모델(ML) 연계.

  · 등록부에 이름·입력 항목(Feature)·버전을 둔다
  · 버전 종류
      trained : ai-core 가 쌓인 실제 결과로 직접 학습한 모델 (listing_ml.py, 콘솔의 "학습" 버튼)
      http    : 사내 ML 서빙 서버 주소 (POST {"model","version","features"} → {"prediction", ...})
      builtin : 코드에 넣어 둔 고정 모델
  · 입력값을 검사해 호출하고 (워크플로우 tool 스텝 `ml_predict`, API `/v1/ml/{model}/predict`, 판매글 초안)
  · 호출 이력과, 나중에 들어온 실제값으로 버전별 정확도(MAE·정확도)를 추적한다.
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

from . import listing_ml, store
from .config import ROOT, settings

MODELS_FILE = ROOT / "app" / "ml_models.yaml"
FEATURE_TYPES = ("number", "bool", "string", "category")
_NAME = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
_VER = re.compile(r"^[A-Za-z0-9_.-]{1,30}$")


class MLError(ValueError):
    pass


BUILTINS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}  # 코드에 넣어 둔 고정 모델 (지금은 없음)


# --------------------------------------------------------------------------
# 등록부
# --------------------------------------------------------------------------


def _check_version_body(b: dict, *, allow_trained: bool = False) -> dict:
    kind = b.get("kind")
    if kind == "trained" and allow_trained:
        if b.get("algo") not in listing_ml.TRAINERS:
            raise MLError(f"없는 학습 방식: {b.get('algo')}")
        return b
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
    raise MLError("kind 는 http 또는 builtin (trained 는 학습 버튼으로만 만든다)")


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
    trainer = b.get("trainer")
    if trainer is not None and trainer not in listing_ml.TRAINERS:
        raise MLError(f"없는 학습 방식: {trainer}")
    return {"description": str(b.get("description", "")), "task": str(b.get("task", "regression")),
            "output": b.get("output") or {"name": "prediction"}, "features": out, "trainer": trainer}


class Registry:
    def __init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        # 새 목록을 따로 다 만든 뒤 마지막에 한 번에 바꾼다 (중간에 실패해도 지금 목록이 그대로 남도록)
        raw = yaml.safe_load(MODELS_FILE.read_text(encoding="utf-8")) if MODELS_FILE.is_file() else {}
        models: dict[str, dict] = {}
        for name, m in (raw.get("models") or {}).items():
            body = _check_model_body(m)
            body["versions"] = {v: {**_check_version_body(vb), "source": "base"}
                                for v, vb in (m.get("versions") or {}).items()}
            body["default_active"] = m.get("active") or next(iter(body["versions"]), None)
            body["source"] = "base"
            models[name] = body
        for row in store.ml_models_db():
            if row["name"] in models:
                continue
            try:
                body = _check_model_body(row["body"])
            except MLError:
                continue
            body.update(versions={}, default_active=None, source="admin")
            models[row["name"]] = body
        for row in store.ml_versions_db():
            m = models.get(row["name"])
            if m is None or row["version"] in m["versions"]:
                continue
            m["versions"][row["version"]] = {**row["body"], "source": "trained" if row["body"].get("kind") == "trained"
                                             else "admin", "created_by": row["created_by"], "created_at": row["created_at"]}
        self.models = models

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
                        "trainer": m.get("trainer"),
                        # 학습 결과물(artifact)은 크고 화면에 필요 없어서 뺀다
                        "versions": [{"version": v, **{k: x for k, x in b.items() if k != "artifact"}}
                                     for v, b in m["versions"].items()]})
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
        store.set_override(f"ml.active.{name}", None if version == m["default_active"] and m["default_active"]
                           else version, user_id)
        store.log_change(user_id, "ml", name, "activate", {"from": before, "to": version})
        return before

    def train(self, name: str, user_id: str, *, activate_if_better: bool = False) -> dict:
        """쌓인 실제 결과로 새 버전을 학습한다. 20% 검증 데이터로 지금 적용 버전과 비교한 점수를 같이 돌려준다."""
        m = self.get(name)
        algo = m.get("trainer")
        if not algo:
            raise MLError(f"{name} 은 ai-core 에서 학습하는 모델이 아닙니다 (http 버전을 등록하세요)")
        tr = listing_ml.TRAINERS[algo]
        samples = store.listing_samples()
        train, test = listing_ml.split(samples)
        try:
            artifact = tr["train"](train)
        except listing_ml.TrainError as e:
            raise MLError(str(e)) from None
        new_eval = tr["eval"](artifact, test)
        cur = self.active(name)
        cur_eval = None
        if cur and m["versions"][cur].get("kind") == "trained":
            cur_eval = tr["eval"](m["versions"][cur]["artifact"], test)
        n = 1 + sum(1 for b in m["versions"].values() if b.get("kind") == "trained")
        version = f"t{n}"
        while version in m["versions"]:
            n += 1
            version = f"t{n}"
        body = {"kind": "trained", "algo": algo, "artifact": artifact, "trained_on": len(train),
                "eval": new_eval, "note": f"학습 {len(train)}건 · 검증 {new_eval.get('n', 0)}건"}
        store.add_ml_version(name, version, body, user_id)
        better = _is_better(tr, new_eval, cur_eval)
        store.log_change(user_id, "ml", name, "train", {"version": version, "eval": new_eval,
                                                        "current": cur, "current_eval": cur_eval})
        self.reload()
        out = {"name": name, "version": version, "trained_on": len(train), "eval": new_eval,
               "current": cur, "current_eval": cur_eval, "better": better, "activated": False}
        if activate_if_better and better:
            self.set_active(name, version, user_id)
            out["activated"] = True
        return out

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
        if ver is None:
            raise MLError(f"{name} 에 적용된 버전이 없습니다 (학습하거나 버전을 등록하세요)")
        if ver not in m["versions"]:
            raise KeyError(f"{name}/{ver}")
        clean = self.validate(name, features)
        vb = m["versions"][ver]
        t0 = time.perf_counter()
        try:
            if vb["kind"] == "trained":
                res = listing_ml.TRAINERS[vb["algo"]]["predict"](vb["artifact"], clean)
            elif vb["kind"] == "builtin":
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
                                    "prediction": pred, "label": res.get("label"), "ok": ok, "error": err,
                                    "ms": ms})
        if not ok:
            raise MLError(f"예측 실패 ({name}/{ver}): {err}")
        return {"prediction_id": pid, "model": name, "version": ver, "prediction": pred,
                "unit": m["output"].get("unit", ""), "output_name": m["output"].get("name", "prediction"),
                "factors": res.get("factors") or res.get("explanation") or [],
                "label": res.get("label"), "score": res.get("score"),
                "range": res.get("range"), "basis": res.get("basis"), "top": res.get("top"),
                "builtin": vb["kind"] == "builtin", "kind": vb["kind"], "ms": ms, "features": clean}


def _is_better(tr: dict, new: dict, cur: dict | None) -> bool:
    key = tr["score"]
    if not new.get("n") or new.get(key) is None:
        return False
    if not cur or cur.get(key) is None:
        return True
    return new[key] < cur[key] if tr["better"] == "lower" else new[key] > cur[key]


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
    value = p["label"] if p.get("label") is not None else f"{p['prediction']}{p['unit']}"
    lines = [f"{p['model']} ({p['version']}): {p['output_name']} = {value}"
             + (f" (범위 {p['range'][0]}~{p['range'][1]}{p['unit']})" if p.get("range") else "")
             + (f" · 근거 {p['basis']}" if p.get("basis") else "")]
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
