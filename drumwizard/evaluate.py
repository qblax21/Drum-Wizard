"""Score hit detection against a corrected hit list: precision / recall / F1 per piece, plus what gets confused.

Detected and true hits are paired one-to-one by time (nearest first, within TOL seconds), whatever their piece.
A pair with different pieces is a confusion; an unpaired true hit is "missed"; an unpaired detected hit is "extra".
Per piece: TP = paired and the same piece, FP = detected as that piece but not a TP, FN = true piece not a TP.
"""
from collections import Counter

from .pieces import Hit

TOL = 0.020          # s: onsets within +-20 ms count as the same hit
MISSED, EXTRA = "(missed)", "(extra)"


def match(truth: list[Hit], pred: list[Hit], tol: float = TOL) -> list[tuple[int, int]]:
    """One-to-one (truth index, pred index) pairs within tol, closest pairs first (ties: earlier hits first)."""
    cand = []
    pt = [h.time for h in pred]
    lo = 0
    for i, h in sorted(enumerate(truth), key=lambda x: x[1].time):
        while lo < len(pt) and pt[lo] < h.time - tol - 1e-9:
            lo += 1
        j = lo
        while j < len(pt) and pt[j] <= h.time + tol + 1e-9:
            cand.append((abs(pt[j] - h.time), i, j))
            j += 1
    pairs, used_t, used_p = [], set(), set()
    for _, i, j in sorted(cand):
        if i not in used_t and j not in used_p:
            used_t.add(i)
            used_p.add(j)
            pairs.append((i, j))
    return sorted(pairs)


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def evaluate(truth: list[Hit], pred: list[Hit], tol: float = TOL) -> dict:
    pairs = match(truth, pred, tol)
    conf: Counter = Counter()          # (true piece or EXTRA, predicted piece or MISSED) -> count
    paired_t = {i for i, _ in pairs}
    paired_p = {j for _, j in pairs}
    for i, j in pairs:
        conf[(truth[i].piece, pred[j].piece)] += 1
    for i, h in enumerate(truth):
        if i not in paired_t:
            conf[(h.piece, MISSED)] += 1
    for j, h in enumerate(pred):
        if j not in paired_p:
            conf[(EXTRA, h.piece)] += 1
    pieces = sorted({h.piece for h in truth} | {h.piece for h in pred})
    per = {}
    for p in pieces:
        tp = conf[(p, p)]
        fp = sum(n for (t, q), n in conf.items() if q == p and t != p)
        fn = sum(n for (t, q), n in conf.items() if t == p and q != p)
        per[p] = _prf(tp, fp, fn) | {"support": sum(1 for h in truth if h.piece == p)}
    onset = _prf(len(pairs), len(pred) - len(pairs), len(truth) - len(pairs))
    confused = sorted(((t, q, n) for (t, q), n in conf.items() if t != q and t != EXTRA and q != MISSED), key=lambda x: (-x[2], x[0], x[1]))
    macro = sum(v["f1"] for v in per.values() if v["support"]) / max(1, sum(1 for v in per.values() if v["support"]))
    return {"tolerance_ms": tol * 1000, "n_true": len(truth), "n_detected": len(pred), "onset": onset, "pieces": per,
            "macro_f1": macro, "piece_accuracy": sum(conf[(p, p)] for p in pieces) / len(pairs) if pairs else 0.0,
            "confusions": [{"true": t, "detected_as": q, "count": n} for t, q, n in confused],
            "matrix": {f"{t}|{q}": n for (t, q), n in sorted(conf.items())}}


def format_report(res: dict, title: str = "") -> str:
    o = res["onset"]
    lines = [title] if title else []
    lines.append(f"{res['n_true']} true hits, {res['n_detected']} detected, onsets within +-{res['tolerance_ms']:.0f} ms")
    lines.append(f"{'':14}{'prec':>7}{'recall':>8}{'F1':>7}{'true':>7}")
    lines.append(f"{'any piece':14}{o['precision']:7.2f}{o['recall']:8.2f}{o['f1']:7.2f}{res['n_true']:7d}")
    for p, v in res["pieces"].items():
        lines.append(f"{p:14}{v['precision']:7.2f}{v['recall']:8.2f}{v['f1']:7.2f}{v['support']:7d}")
    lines.append(f"macro F1 {res['macro_f1']:.2f};  right piece for {res['piece_accuracy']:.0%} of the hits that were found")
    if res["confusions"]:
        lines.append("confused (true -> detected as):  " + ",  ".join(f"{c['true']} -> {c['detected_as']} x{c['count']}" for c in res["confusions"][:8]))
    return "\n".join(lines)
