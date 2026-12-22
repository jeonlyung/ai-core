"""업무 규칙(Rule) 엔진.

규칙은 두 종류다.

  guard     입출력 정책. 게이트웨이가 모든 요청에 적용한다.
              stage  input(모델에 넣기 전) | output(사용자에게 주기 전)
              match  keywords(하나라도 포함) / regex
              action block(거절) | warn(기록만) | mask(가림) | append(문구 덧붙임)
  decision  업무 판단 규칙. 워크플로우의 `type: rule` 스텝이 쓴다.
              ruleset 묶음 이름 (app/rules/*.yaml 의 rulesets)
              when   {all: [조건...]} 또는 {any: [조건...]}, 조건 = {field, op, value}
              result 판단 결과, reason 사유 (${필드} 치환)
            우선순위(priority 작은 것)가 먼저. 처음 걸린 규칙의 result 가 결론, 걸린 규칙은 모두 사유로 남긴다.

배포 파일(app/rules/*.yaml)이 기본값이고, 관리자가 콘솔에서 고치거나 새로 만든 규칙은 DB 에 저장되어
같은 id 면 DB 쪽이 이긴다. 저장·켜고 끄기·삭제는 change_log 에 남는다.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

import yaml

from . import store
from .config import settings

KINDS = ("guard", "decision")
STAGES = ("input", "output")
ACTIONS = ("block", "warn", "mask", "append")
OPS = ("==", "!=", ">", ">=", "<", "<=", "in", "not_in", "contains", "exists")
MAX_REGEX = 500
_ID = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")
_VAR = re.compile(r"\$\{\s*([A-Za-z0-9_]+)\s*\}")


class RuleError(ValueError):
    pass


# --------------------------------------------------------------------------
# 검증
# --------------------------------------------------------------------------


def validate(rule: dict[str, Any]) -> dict[str, Any]:
    """규칙 하나를 검사하고 기본값을 채운 사본을 돌려준다."""
    r = copy.deepcopy(rule)
    if not _ID.match(str(r.get("id", ""))):
        raise RuleError("id 는 영문·숫자·-_. 로 1~40자")
    if r.get("kind") not in KINDS:
        raise RuleError(f"kind 는 {KINDS} 중 하나")
    r["name"] = str(r.get("name") or r["id"])[:100]
    r["description"] = str(r.get("description", ""))[:500]
    r["enabled"] = bool(r.get("enabled", True))
    try:
        r["priority"] = int(r.get("priority", 100))
    except (TypeError, ValueError):
        raise RuleError("priority 는 숫자") from None

    if r["kind"] == "guard":
        if r.get("stage") not in STAGES:
            raise RuleError(f"stage 는 {STAGES} 중 하나")
        if r.get("action") not in ACTIONS:
            raise RuleError(f"action 은 {ACTIONS} 중 하나")
        m = r.get("match") or {}
        kws = [str(k) for k in (m.get("keywords") or []) if str(k).strip()]
        rx = str(m.get("regex") or "")
        if not kws and not rx:
            raise RuleError("match 에 keywords 또는 regex 가 필요합니다")
        if len(kws) > 200 or any(len(k) > 200 for k in kws):
            raise RuleError("keywords 는 200개, 각 200자 이하")
        if len(rx) > MAX_REGEX:
            raise RuleError(f"regex 는 {MAX_REGEX}자 이하")
        if rx:
            try:
                re.compile(rx)
            except re.error as e:
                raise RuleError(f"regex 오류: {e}") from None
        r["match"] = {"keywords": kws, "regex": rx}
        r["workflows"] = list(r.get("workflows") or ["*"])
        r["message"] = str(r.get("message", ""))[:1000]
        if r["action"] in ("block", "append") and not r["message"]:
            raise RuleError("block·append 는 message 가 필요합니다")
    else:
        if not r.get("ruleset"):
            raise RuleError("decision 규칙은 ruleset 이 필요합니다")
        when = r.get("when") or {}
        if isinstance(when, list):
            when = {"all": when}
        conds = (when.get("all") or []) + (when.get("any") or [])
        if not conds:
            raise RuleError("when 에 조건이 하나 이상 필요합니다")
        if len(conds) > 50:
            raise RuleError("조건은 50개 이하")
        for c in conds:
            if not isinstance(c, dict) or not c.get("field") or c.get("op") not in OPS:
                raise RuleError(f"조건 형식: {{field, op({', '.join(OPS)}), value}} — 받은 값 {c}")
        r["when"] = {k: v for k, v in when.items() if k in ("all", "any") and v}
        if not r.get("result"):
            raise RuleError("decision 규칙은 result 가 필요합니다")
        r["result"] = str(r["result"])[:100]
        r["reason"] = str(r.get("reason", ""))[:500]
    return r


# --------------------------------------------------------------------------
# 저장소: 배포 YAML + 관리자 수정분(DB)
# --------------------------------------------------------------------------


class RuleBook:
    def __init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        # 새 상태를 지역 변수에 다 만든 뒤 마지막에 한 번에 바꾼다 (중간에 실패해도 지금 규칙이 그대로 남도록)
        base: dict[str, dict] = {}
        rulesets: dict[str, dict] = {}
        d = settings.rules_dir
        for p in sorted(d.glob("*.yaml")) if d.is_dir() else []:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            for name, rs in (raw.get("rulesets") or {}).items():
                rulesets[name] = {"description": rs.get("description", ""),
                                  "default": rs.get("default", "")}
            for r in raw.get("rules") or []:
                v = validate(r)
                base[v["id"]] = v
        db = {row["id"]: row for row in store.rule_defs_db()}
        merged: dict[str, dict] = {}
        for rid, r in base.items():
            merged[rid] = {**r, "_source": "base", "_version": 0}
        for rid, row in db.items():
            if row["deleted"]:
                merged.pop(rid, None)
                continue
            try:
                v = validate(row["body"])
            except RuleError:
                continue  # 손상된 행은 건너뛴다 (배포 기본값 유지)
            merged[rid] = {**v, "_source": "modified" if rid in base else "admin",
                           "_version": row["version"], "_changed_by": row["changed_by"],
                           "_changed_at": row["changed_at"]}
        rules = dict(sorted(merged.items(), key=lambda kv: (kv[1]["priority"], kv[0])))
        compiled: dict[str, re.Pattern[str] | None] = {
            rid: (re.compile(r["match"]["regex"], re.I) if r["kind"] == "guard" and r["match"]["regex"] else None)
            for rid, r in rules.items()
        }
        self.base, self.rulesets, self.db, self.rules, self._compiled = base, rulesets, db, rules, compiled

    # ---- 조회 ----------------------------------------------------------

    def list(self) -> list[dict]:
        return [public(r) for r in self.rules.values()]

    def get(self, rule_id: str) -> dict:
        if rule_id not in self.rules:
            raise KeyError(rule_id)
        return public(self.rules[rule_id])

    # ---- 변경 (관리자) ---------------------------------------------------

    def save(self, rule: dict, user_id: str) -> dict:
        v = validate(rule)
        if v["kind"] == "decision" and v["ruleset"] not in self.rulesets:
            raise RuleError(f"없는 ruleset: {v['ruleset']} (있는 것: {', '.join(self.rulesets) or '없음'})")
        before = public(self.rules[v["id"]]) if v["id"] in self.rules else None
        version = store.save_rule_def(v["id"], v, user_id)
        store.log_change(user_id, "rule", v["id"], "update" if before else "create",
                         {"version": version, "before": before, "after": v})
        self.reload()
        return self.get(v["id"])

    def set_enabled(self, rule_id: str, enabled: bool, user_id: str) -> dict:
        r = {k: v for k, v in self.get(rule_id).items() if not k.startswith("_")}
        r["enabled"] = enabled
        version = store.save_rule_def(rule_id, validate(r), user_id)
        store.log_change(user_id, "rule", rule_id, "enable" if enabled else "disable", {"version": version})
        self.reload()
        return self.get(rule_id)

    def delete(self, rule_id: str, user_id: str) -> str:
        """관리자가 만든 규칙은 삭제, 배포 기본 규칙은 '삭제 표시'(되돌리기 가능)."""
        before = self.get(rule_id)
        if rule_id in self.base:
            store.save_rule_def(rule_id, before, user_id, deleted=True)
            how = "hidden"
        else:
            store.drop_rule_def(rule_id)
            how = "deleted"
        store.log_change(user_id, "rule", rule_id, "delete", {"before": before, "how": how})
        self.reload()
        return how

    def reset(self, rule_id: str, user_id: str) -> dict:
        """배포 기본값으로 되돌린다 (수정·삭제 표시를 지움)."""
        if rule_id not in self.base:
            raise KeyError(rule_id)
        store.drop_rule_def(rule_id)
        store.log_change(user_id, "rule", rule_id, "reset", {})
        self.reload()
        return self.get(rule_id)

    # ---- 실행 ----------------------------------------------------------

    def guards(self, stage: str, workflow: str) -> list[dict]:
        return [r for r in self.rules.values()
                if r["kind"] == "guard" and r["enabled"] and r["stage"] == stage
                and ("*" in r["workflows"] or workflow in r["workflows"])]

    def apply_guards(self, stage: str, text: str, workflow: str) -> "GuardResult":
        out = GuardResult(text=text)
        for r in self.guards(stage, workflow):
            spans = self._find(r, out.text)
            if not spans:
                continue
            out.hits.append({"rule_id": r["id"], "name": r["name"], "kind": "guard",
                             "stage": stage, "action": r["action"], "message": r["message"]})
            if r["action"] == "block":
                out.blocked, out.message = True, r["message"]
                break
            if r["action"] == "mask":
                out.text = self._mask(r, out.text)
            elif r["action"] == "append" and r["message"] not in out.text:
                out.text = out.text.rstrip() + "\n\n" + r["message"]
        return out

    def _find(self, r: dict, text: str) -> list[str]:
        low = text.lower()
        found = [k for k in r["match"]["keywords"] if k.lower() in low]
        rx = self._compiled.get(r["id"])
        if rx is not None:
            found += [m.group(0) for m in rx.finditer(text)][:20]
        return found

    def _mask(self, r: dict, text: str) -> str:
        for k in r["match"]["keywords"]:
            text = re.sub(re.escape(k), "***", text, flags=re.I)
        rx = self._compiled.get(r["id"])
        return rx.sub("***", text) if rx is not None else text

    def decide(self, ruleset: str, facts: dict[str, Any]) -> dict:
        if ruleset not in self.rulesets:
            raise KeyError(ruleset)
        matched, missing = [], set()
        for r in self.rules.values():
            if r["kind"] != "decision" or not r["enabled"] or r["ruleset"] != ruleset:
                continue
            ok, miss = _match_when(r["when"], facts)
            missing |= miss
            if ok:
                matched.append({"rule_id": r["id"], "name": r["name"], "result": r["result"],
                                "reason": _fill(r["reason"], facts), "priority": r["priority"]})
        decision = matched[0]["result"] if matched else self.rulesets[ruleset]["default"]
        return {"ruleset": ruleset, "decision": decision, "matched": matched,
                "missing": sorted(missing), "default_used": not matched}


@dataclass
class GuardResult:
    text: str
    blocked: bool = False
    message: str = ""
    hits: list[dict] = field(default_factory=list)


def public(r: dict) -> dict:
    out = {k: v for k, v in r.items() if not k.startswith("_")}
    out.update({"source": r.get("_source", "admin"), "version": r.get("_version", 0),
                "changed_by": r.get("_changed_by"), "changed_at": r.get("_changed_at")})
    return out


# --------------------------------------------------------------------------
# 조건 평가
# --------------------------------------------------------------------------


def _num(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        s = v.strip().replace(",", "")
        if s.lower() in ("true", "false"):
            return s.lower() == "true"
        try:
            return float(s)
        except ValueError:
            return v.strip()
    return v


def _cond(c: dict, facts: dict) -> tuple[bool, bool]:
    """(맞는지, 값이 없었는지)"""
    f, op = c["field"], c["op"]
    present = f in facts and facts[f] not in (None, "")
    if op == "exists":
        return present == bool(c.get("value", True)), False
    if not present:
        return False, True
    left, right = _num(facts[f]), c.get("value")
    try:
        if op in ("in", "not_in"):
            pool = [_num(x) for x in (right or [])]
            return (left in pool) == (op == "in"), False
        if op == "contains":
            return str(right) in str(facts[f]), False
        right = _num(right)
        return {
            "==": lambda: left == right, "!=": lambda: left != right,
            ">": lambda: left > right, ">=": lambda: left >= right,
            "<": lambda: left < right, "<=": lambda: left <= right,
        }[op](), False
    except TypeError:  # 숫자와 글자를 비교하는 등
        return False, False


def _match_when(when: dict, facts: dict) -> tuple[bool, set[str]]:
    missing: set[str] = set()
    ok = True
    if when.get("all"):
        for c in when["all"]:
            hit, miss = _cond(c, facts)
            if miss:
                missing.add(c["field"])
            ok = ok and hit
    if when.get("any"):
        res = []
        for c in when["any"]:
            hit, miss = _cond(c, facts)
            if miss:
                missing.add(c["field"])
            res.append(hit)
        ok = ok and any(res)
    return ok, missing


def _fill(text: str, facts: dict) -> str:
    return _VAR.sub(lambda m: str(facts.get(m.group(1), "?")), text)


def format_decision(d: dict) -> str:
    lines = [f"판단: {d['decision']}" + (" (해당 규칙 없음 → 기본값)" if d["default_used"] else "")]
    for m in d["matched"]:
        lines.append(f"- [{m['rule_id']}] {m['name']} → {m['result']}" + (f": {m['reason']}" if m["reason"] else ""))
    if d["missing"]:
        lines.append(f"(입력 누락: {', '.join(d['missing'])})")
    return "\n".join(lines)


_book: RuleBook | None = None


def get_rules() -> RuleBook:
    global _book
    if _book is None:
        _book = RuleBook()
    return _book
