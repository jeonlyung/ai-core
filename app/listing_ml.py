"""중고장터 판매글용 ML: 추천 가격 · 카테고리 분류.

학습 데이터는 업무 시스템이 알려 준 실제 결과(listing_sample)다 — 판매자가 최종으로 올린 제목·카테고리·가격,
그리고 판매완료 가격. 별도 ML 서버 없이 ai-core 안에서 학습할 수 있는 가벼운 모델을 쓴다.

  listing_price     비슷한 상품 찾기(k-최근접) → 가중 중앙값.  비슷한 게 없으면 카테고리 중앙값 → 전체 중앙값
                    판매완료 가격은 실제 시세라 등록 가격보다 2배 가중
  listing_category  나이브 베이즈 (단어 + 글자 2-gram)

학습할 때 데이터의 20% 를 떼어 검증하고(같은 상품은 늘 같은 쪽), 지금 적용 중인 버전과 같은 검증 데이터로 비교한다.
나중에 사내 ML 서버가 생기면 그 주소를 http 버전으로 등록하고 적용만 바꾸면 된다 (입출력 형식 동일).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any

MIN_SAMPLES = 10
MAX_ITEMS = 20_000          # 가격 모델이 들고 있을 상품 수 (최근 것 우선)
MAX_VOCAB_PER_CLASS = 3000
K_NEIGHBORS = 7
MIN_SIMILARITY = 0.15
_WORD = re.compile(r"[0-9A-Za-z가-힣]+")
_STOP = {"판매", "판매합니다", "팝니다", "팔아요", "새상품", "중고", "급처", "택포", "무료", "나눔", "합니다", "해요",
         # 거의 모든 글에 들어가는 말 → 비슷한 상품 찾기에 방해만 된다
         "강아지", "반려견", "애견", "멍멍이", "댕댕이", "사이즈", "세트", "새것", "거의"}


class TrainError(ValueError):
    pass


# --------------------------------------------------------------------------
# 글 → 특징
# --------------------------------------------------------------------------


def tokens(text: str) -> list[str]:
    """단어 + 한글 2-gram. '하네스'·'하네스조끼' 처럼 띄어쓰기가 달라도 겹치게."""
    out: list[str] = []
    for w in _WORD.findall((text or "").lower()):
        if w in _STOP or len(w) < 2:
            continue
        out.append(w)
        if len(w) > 2 and re.search(r"[가-힣]", w):
            out += [w[i:i + 2] for i in range(len(w) - 1)]
    return out


def _holdout(item_id: str) -> bool:
    return int(hashlib.sha1(str(item_id).encode()).hexdigest(), 16) % 5 == 0


def split(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    train = [s for s in samples if not _holdout(s["item_id"])]
    test = [s for s in samples if _holdout(s["item_id"])]
    return train, test


def _weighted_median(pairs: list[tuple[float, float]]) -> float:
    pairs = sorted(pairs)
    half = sum(w for _, w in pairs) / 2
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= half:
            return v
    return pairs[-1][0]


def _quantile(vals: list[float], q: float) -> float:
    vals = sorted(vals)
    if not vals:
        return 0.0
    i = (len(vals) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return vals[lo] + (vals[hi] - vals[lo]) * (i - lo)


def _round_price(p: float) -> int:
    p = max(0.0, p)
    return int(round(p, -2)) if p >= 1000 else int(round(p))


# --------------------------------------------------------------------------
# 가격
# --------------------------------------------------------------------------


def price_target(s: dict) -> tuple[float, float] | None:
    """(가격, 가중치). 판매완료 가격이 있으면 그것을 2배 가중. 나눔(0원)은 학습에서 뺀다."""
    if s.get("sold") and (s.get("sold_price") or 0) > 0:
        return float(s["sold_price"]), 2.0
    if (s.get("price") or 0) > 0:
        return float(s["price"]), 1.0
    return None


def _stats(vals: list[float]) -> dict:
    return {"median": _quantile(vals, 0.5), "p25": _quantile(vals, 0.25), "p75": _quantile(vals, 0.75), "n": len(vals)}


def train_price(samples: list[dict]) -> dict:
    rows = [(s, t) for s in samples if (t := price_target(s))]
    if len(rows) < MIN_SAMPLES:
        raise TrainError(f"가격이 있는 학습 데이터가 부족합니다 ({len(rows)}건, 최소 {MIN_SAMPLES}건)")
    rows = rows[-MAX_ITEMS:]
    by_cat: dict[str, list[float]] = {}
    for s, (p, _) in rows:
        by_cat.setdefault(s.get("category") or "", []).append(p)
    return {
        "global": _stats([p for _, (p, _) in rows]),
        "categories": {c: _stats(v) for c, v in by_cat.items()},
        "items": [[s.get("category") or "", sorted(set(tokens(s.get("title") or ""))), p, w] for s, (p, w) in rows],
    }


def predict_price(art: dict, f: dict) -> dict:
    cat = str(f.get("category") or "")
    q = set(tokens(str(f.get("text") or "")))
    scored = []
    if q:
        for c, toks, p, w in art["items"]:
            if not toks:
                continue
            inter = len(q.intersection(toks))
            if not inter:
                continue
            sim = inter / len(q.union(toks))
            if c == cat:
                sim *= 1.5  # 같은 카테고리를 더 믿는다
            if sim >= MIN_SIMILARITY:
                scored.append((sim, p, w))
    scored.sort(reverse=True)
    top = scored[:K_NEIGHBORS]
    if len(top) >= 2:
        pred = _weighted_median([(p, w * s) for s, p, w in top])
        prices = [p for _, p, _ in top]
        lo, hi, basis = _quantile(prices, 0.25), _quantile(prices, 0.75), f"비슷한 상품 {len(top)}건"
    elif cat in art["categories"]:
        st = art["categories"][cat]
        pred, lo, hi, basis = st["median"], st["p25"], st["p75"], f"같은 카테고리 {st['n']}건 중앙값"
    else:
        st = art["global"]
        pred, lo, hi, basis = st["median"], st["p25"], st["p75"], f"전체 {st['n']}건 중앙값"
    lo, hi = min(lo, pred), max(hi, pred)  # 가중 중앙값이 범위 밖으로 나가지 않게
    return {"prediction": _round_price(pred), "range": [_round_price(lo), _round_price(hi)],
            "basis": basis, "neighbors": len(top)}


def eval_price(art: dict, test: list[dict]) -> dict:
    errs, rel, within = [], [], 0
    for s in test:
        t = price_target(s)
        if not t:
            continue
        out = predict_price(art, {"category": s.get("category"), "text": s.get("title")})
        errs.append(abs(out["prediction"] - t[0]))
        rel.append(abs(out["prediction"] - t[0]) / t[0])
        if out["range"][0] <= t[0] <= out["range"][1]:
            within += 1
    if not errs:
        return {"n": 0}
    return {"n": len(errs), "mae": round(sum(errs) / len(errs)), "mape": round(sum(rel) / len(rel), 3),
            "in_range": round(within / len(errs), 3)}


# --------------------------------------------------------------------------
# 카테고리
# --------------------------------------------------------------------------


def train_category(samples: list[dict]) -> dict:
    rows = [s for s in samples if s.get("category") and tokens(s.get("title") or "")]
    classes = Counter(s["category"] for s in rows)
    if len(rows) < MIN_SAMPLES or len(classes) < 2:
        raise TrainError(f"카테고리 학습 데이터가 부족합니다 ({len(rows)}건 · {len(classes)}종, 최소 {MIN_SAMPLES}건 · 2종)")
    counts: dict[str, Counter] = {c: Counter() for c in classes}
    for s in rows:
        counts[s["category"]].update(tokens(s["title"]))
    vocab = set()
    model = {}
    for c, cnt in counts.items():
        top = dict(cnt.most_common(MAX_VOCAB_PER_CLASS))
        vocab.update(top)
        model[c] = {"docs": classes[c], "total": sum(top.values()), "tokens": top}
    return {"classes": model, "vocab": len(vocab), "docs": len(rows)}


def predict_category(art: dict, f: dict) -> dict:
    toks = tokens(str(f.get("text") or ""))
    v = max(art["vocab"], 1)
    logp = {}
    for c, m in art["classes"].items():
        lp = math.log(m["docs"] / art["docs"])
        for t in toks:
            lp += math.log((m["tokens"].get(t, 0) + 1) / (m["total"] + v))
        logp[c] = lp
    top = max(logp.values())
    z = sum(math.exp(x - top) for x in logp.values())
    probs = sorted(((math.exp(x - top) / z, c) for c, x in logp.items()), reverse=True)
    conf, label = probs[0]
    if not toks:
        conf = 0.0  # 글이 없으면 사전확률뿐이라 믿지 않는다
    return {"prediction": round(conf, 4), "label": label,
            "top": [{"label": c, "p": round(p, 3)} for p, c in probs[:3]]}


def eval_category(art: dict, test: list[dict]) -> dict:
    rows = [s for s in test if s.get("category") and tokens(s.get("title") or "")]
    if not rows:
        return {"n": 0}
    ok = sum(1 for s in rows if predict_category(art, {"text": s["title"]})["label"] == s["category"])
    return {"n": len(rows), "accuracy": round(ok / len(rows), 3)}


# --------------------------------------------------------------------------
# 등록부(ml.py)가 쓰는 표
# --------------------------------------------------------------------------

TRAINERS: dict[str, dict[str, Any]] = {
    "listing_price": {"train": train_price, "predict": predict_price, "eval": eval_price,
                      "score": "mae", "better": "lower"},
    "listing_category": {"train": train_category, "predict": predict_category, "eval": eval_category,
                         "score": "accuracy", "better": "higher"},
}
