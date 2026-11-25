"""프롬프트 관리 + 버전관리.

제품이 프롬프트 템플릿을 열어주지 않는 경우가 많아, 중계 계층이 직접 들고 있는다.
app/prompts/*.yaml 에 버전별로 적어 두고 active 를 바꿔 끼운다.
치환은 {{변수}} 형태 (본문에 중괄호가 섞여도 안전하게).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from .config import settings


@dataclass
class Prompt:
    name: str
    version: str
    system: str
    user: str


class PromptRegistry:
    def __init__(self, directory: Path | None = None) -> None:
        self.dir = directory or settings.prompts_dir
        self.reload()

    def reload(self) -> None:
        self._raw: dict[str, dict] = {}
        for p in sorted(self.dir.glob("*.yaml")):
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            self._raw[data["name"]] = {"path": p, **data}

    def names(self) -> list[str]:
        return sorted(self._raw)

    def info(self) -> list[dict]:
        return [
            {
                "name": n,
                "active": d["active"],
                "versions": sorted(d["versions"]),
                "description": d.get("description", ""),
            }
            for n, d in self._raw.items()
        ]

    def get(self, name: str, version: str | None = None) -> Prompt:
        d = self._raw[name]
        v = version or d["active"]
        body = d["versions"][v]
        return Prompt(name, v, body.get("system", ""), body.get("user", ""))

    def set_active(self, name: str, version: str) -> None:
        d = self._raw[name]
        if version not in d["versions"]:
            raise KeyError(version)
        d["active"] = version
        path: Path = d["path"]
        dump = {k: v for k, v in d.items() if k != "path"}
        path.write_text(
            yaml.safe_dump(dump, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    def render(self, name: str, version: str | None = None, **vars_) -> tuple[Prompt, list[dict]]:
        p = self.get(name, version)
        sys_ = _fill(p.system, vars_)
        usr = _fill(p.user, vars_)
        msgs = [{"role": "system", "content": sys_}, {"role": "user", "content": usr}]
        return Prompt(p.name, p.version, sys_, usr), msgs


_VAR = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def _fill(text: str, vars_: dict) -> str:
    return _VAR.sub(lambda m: str(vars_.get(m.group(1), "")), text)


_registry: PromptRegistry | None = None


def get_prompts() -> PromptRegistry:
    global _registry
    if _registry is None:
        _registry = PromptRegistry()
    return _registry
