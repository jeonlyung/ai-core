"""프롬프트 관리 + 버전관리.

제품이 프롬프트 템플릿을 열어주지 않는 경우가 많아, 중계 계층이 직접 들고 있는다.

  · app/prompts/*.yaml  : 기본 프롬프트(이미지에 들어 있음, 읽기 전용)
  · DB(prompt_version)   : 관리자가 콘솔에서 만든 새 버전
  · DB(setting_override) : 지금 적용 중인 버전 (YAML 의 active 보다 우선)

운영 중 바꾼 내용은 DB 에만 쓰므로 컨테이너를 다시 띄워도 남는다(DB 가 영구 볼륨에 있을 때).
치환은 {{변수}} 형태 (본문에 중괄호가 섞여도 안전하게).
"""

from __future__ import annotations

import contextvars
import difflib
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import store
from .config import settings

MAX_TEXT = 20_000  # system / user 각각 글자 수 상한
_VAR = re.compile(r"\{\{\s*(\w+)\s*\}\}")
_VERSION = re.compile(r"^v(\d+)$")

# 품질 평가처럼 "이번 실행만 다른 버전으로" 돌릴 때 쓰는 일시 지정 (적용 버전은 건드리지 않음)
_pinned: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar("prompt_pins", default=None)


@dataclass
class Prompt:
    name: str
    version: str
    system: str
    user: str


class PromptError(ValueError):
    """화면에 그대로 보여 줄 수 있는 입력 오류"""


def variables(text: str) -> list[str]:
    return sorted(set(_VAR.findall(text or "")))


class PromptRegistry:
    def __init__(self, directory: Path | None = None) -> None:
        self.dir = directory or settings.prompts_dir
        self.reload()

    # ------------------------------------------------------------------
    # 적재
    # ------------------------------------------------------------------

    def reload(self) -> None:
        self._raw: dict[str, dict] = {}
        for p in sorted(self.dir.glob("*.yaml")):
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            versions = {v: {**body, "source": "file", "note": body.get("note", ""),
                            "created_by": "", "created_at": ""}
                        for v, body in data["versions"].items()}
            self._raw[data["name"]] = {"description": data.get("description", ""),
                                       "default_active": data["active"], "versions": versions}
        for row in store.prompt_versions_db():
            d = self._raw.get(row["name"])
            if d is None or row["version"] in d["versions"]:
                continue  # 없는 프롬프트이거나 파일 버전과 이름이 겹치면 파일이 우선
            d["versions"][row["version"]] = {
                "system": row["system"], "user": row["user"], "source": "admin",
                "note": row["note"] or "", "created_by": row["created_by"], "created_at": row["created_at"]}

    def names(self) -> list[str]:
        return sorted(self._raw)

    def active(self, name: str) -> str:
        d = self._raw[name]
        override = store.get_override(f"prompt.active.{name}")
        return override if override in d["versions"] else d["default_active"]

    def info(self) -> list[dict]:
        out = []
        for n, d in sorted(self._raw.items()):
            active = self.active(n)
            out.append({
                "name": n, "description": d["description"], "active": active,
                "default_active": d["default_active"],
                "versions": sorted(d["versions"], key=_version_key),
                "detail": [{"version": v, "source": b["source"], "note": b["note"],
                            "created_by": b["created_by"], "created_at": b["created_at"],
                            "variables": variables(b.get("system", "") + b.get("user", ""))}
                           for v, b in sorted(d["versions"].items(), key=lambda kv: _version_key(kv[0]))],
            })
        return out

    # ------------------------------------------------------------------
    # 조회 · 렌더
    # ------------------------------------------------------------------

    def get(self, name: str, version: str | None = None) -> Prompt:
        d = self._raw[name]
        v = version or (_pinned.get() or {}).get(name) or self.active(name)
        body = d["versions"][v]
        return Prompt(name, v, body.get("system", ""), body.get("user", ""))

    def render(self, name: str, version: str | None = None, **vars_) -> tuple[Prompt, list[dict]]:
        p = self.get(name, version)
        sys_ = _fill(p.system, vars_)
        usr = _fill(p.user, vars_)
        msgs = [{"role": "system", "content": sys_}, {"role": "user", "content": usr}]
        return Prompt(p.name, p.version, sys_, usr), msgs

    # ------------------------------------------------------------------
    # 변경 (관리자)
    # ------------------------------------------------------------------

    def set_active(self, name: str, version: str, user_id: str = "system") -> str:
        d = self._raw[name]
        if version not in d["versions"]:
            raise KeyError(version)
        before = self.active(name)
        # 기본값으로 되돌리는 경우는 덮어쓰기를 지운다 (이미지의 YAML 을 따라가게)
        store.set_override(f"prompt.active.{name}", None if version == d["default_active"] else version, user_id)
        store.log_change(user_id, "prompt", name, "activate", {"from": before, "to": version})
        return before

    def create_version(self, name: str, system: str, user: str, note: str, user_id: str) -> dict:
        if name not in self._raw:
            raise KeyError(name)
        system, user, note = (system or "").strip(), (user or "").strip(), (note or "").strip()[:500]
        if not system and not user:
            raise PromptError("system 과 user 중 하나는 내용이 있어야 합니다.")
        if len(system) > MAX_TEXT or len(user) > MAX_TEXT:
            raise PromptError(f"system·user 는 각각 {MAX_TEXT:,}자까지 쓸 수 있습니다.")
        d = self._raw[name]
        nums = [int(m.group(1)) for v in d["versions"] if (m := _VERSION.match(v))]
        version = f"v{max(nums, default=0) + 1}"

        # 지금 적용 중인 버전과 변수({{...}})를 비교해 빠졌거나 새로 생긴 것을 알려 준다
        cur = self.get(name, self.active(name))
        cur_vars = set(variables(cur.system + cur.user))
        new_vars = set(variables(system + user))
        warnings = []
        if missing := sorted(cur_vars - new_vars):
            warnings.append(f"지금 버전에 있던 변수가 빠졌습니다: {', '.join(missing)}")
        if extra := sorted(new_vars - cur_vars):
            warnings.append(f"워크플로우가 넘기지 않는 변수일 수 있습니다(빈칸으로 채워짐): {', '.join(extra)}")

        store.add_prompt_version(name, version, system, user, note, user_id)
        store.log_change(user_id, "prompt", name, "create", {"version": version, "note": note})
        self.reload()
        return {"name": name, "version": version, "warnings": warnings}

    def diff(self, name: str, a: str, b: str) -> str:
        pa, pb = self.get(name, a), self.get(name, b)
        left = f"# system\n{pa.system}\n# user\n{pa.user}\n".splitlines(keepends=True)
        right = f"# system\n{pb.system}\n# user\n{pb.user}\n".splitlines(keepends=True)
        return "".join(difflib.unified_diff(left, right, fromfile=f"{name}@{a}", tofile=f"{name}@{b}"))


class pinned:
    """with pinned({"answer": "v1"}): ... 블록 안에서만 지정한 버전으로 렌더한다 (품질 평가용)."""

    def __init__(self, pins: dict[str, str]) -> None:
        self.pins = pins or {}

    def __enter__(self):
        self._token = _pinned.set({**(_pinned.get() or {}), **self.pins})
        return self

    def __exit__(self, *exc):
        _pinned.reset(self._token)


def _version_key(v: str) -> tuple[int, str]:
    m = _VERSION.match(v)
    return (int(m.group(1)) if m else 10**6, v)


def _fill(text: str, vars_: dict) -> str:
    return _VAR.sub(lambda m: str(vars_.get(m.group(1), "")), text)


_registry: PromptRegistry | None = None


def get_prompts() -> PromptRegistry:
    global _registry
    if _registry is None:
        _registry = PromptRegistry()
    return _registry
