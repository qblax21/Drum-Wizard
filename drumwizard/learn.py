"""Optional in-house hit classifier, learned only from hit lists you corrected yourself.

No third-party weights: a scikit-learn random forest on a few dozen per-hit features (pitch, tonality, band
energies, spectral shape, decay, level). It labels the same onset slices the rule-based `classify_hit` labels, and
it can also learn to drop onsets you deleted (label "none").

Training examples come from truth files (see truth.py): the detector's onsets on the saved drum stem are paired
with your corrected hits (+-20 ms). A paired onset gets your piece; an onset you deleted becomes "none"; a hit you
added that the detector never found cannot teach the classifier anything and is counted as unreachable.

The model file is a joblib pickle. Loading a pickle can run code, so only load models you trained yourself.
"""
import os
from collections import Counter
from pathlib import Path

import numpy as np

from .pieces import Hit, classify_hit, detect_hits, onset_segments, pitch_feats

NONE = "none"          # label for onsets that are not real hits
MIN_NONE = 5           # learn "none" only with at least this many deleted onsets
FORMAT = 1
BANDS = [(20, 80), (80, 150), (150, 300), (300, 600), (600, 1200), (1200, 2500), (2500, 5000), (5000, 9000), (9000, 20000)]
FEATURES = (["f0", "tonality", "hi2k", "has_pitch", "velocity"] + [f"band_{lo}_{hi}" for lo, hi in BANDS]
            + ["log_centroid", "flatness", "rolloff85", "zcr", "tail_ratio", "decay_50_150", "decay_150_250", "log_len"])


def hit_features(seg: np.ndarray, sr: int, velocity: int = 90) -> np.ndarray:
    """One feature row for a hit slice (seg starts ~3 ms before the attack, like the detector's slices)."""
    pf = pitch_feats(seg, sr)
    f0, ton, hi = pf if pf else (0.0, 0.0, 0.0)
    n = min(len(seg), int(0.25 * sr))
    s = np.asarray(seg[:n], dtype=np.float64)
    if n < 64:
        s = np.pad(s, (0, 64 - n))
        n = 64
    spec = np.abs(np.fft.rfft(s * np.hanning(n))) ** 2
    f = np.fft.rfftfreq(n, 1 / sr)
    tot = spec.sum() + 1e-12
    bands = [spec[(f >= lo) & (f < hi_)].sum() / tot for lo, hi_ in BANDS]
    centroid = (f * spec).sum() / tot
    cum = np.cumsum(spec) / tot
    rolloff = f[min(np.searchsorted(cum, 0.85), len(f) - 1)]
    flat = np.exp(np.mean(np.log(spec + 1e-12))) / (spec.mean() + 1e-12)
    zcr = np.mean(np.abs(np.diff(np.signbit(s).astype(np.int8))))
    env = np.abs(s)

    def rms(a, b):
        part = env[int(a * sr):int(b * sr)]
        return float(np.sqrt(np.mean(part ** 2))) if len(part) else 0.0
    e0, e1, e2 = rms(0, 0.05), rms(0.05, 0.15), rms(0.15, 0.25)
    tail = env[n // 2:].mean() / (env[: n // 4].mean() + 1e-12)
    return np.array([f0, ton, hi, float(pf is not None), velocity / 127, *bands, np.log10(centroid + 1), flat,
                     rolloff / 1000, zcr, tail, np.log10((e1 + 1e-9) / (e0 + 1e-9)), np.log10((e2 + 1e-9) / (e0 + 1e-9)),
                     np.log10(len(seg) / sr + 1e-3)], dtype=np.float64)


class HitClassifier:
    """A trained model plus what it was trained on. `predict` gives a piece (or None to drop the onset) per slice."""

    def __init__(self, model, classes: list[str], info: dict | None = None):
        self.model, self.classes, self.info = model, classes, info or {}

    def predict(self, segs: list[np.ndarray], sr: int, velocities: list[int] | None = None) -> list[str | None]:
        if not segs:
            return []
        vels = velocities or [90] * len(segs)
        X = np.stack([hit_features(s, sr, v) for s, v in zip(segs, vels)])
        return [None if p == NONE else str(p) for p in self.model.predict(X)]

    def save(self, path: str | Path) -> None:
        import joblib
        joblib.dump({"format": FORMAT, "features": FEATURES, "model": self.model, "classes": self.classes,
                     "info": self.info}, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "HitClassifier":
        import joblib
        d = joblib.load(str(path))
        if d.get("format") != FORMAT or d.get("features") != FEATURES:
            raise ValueError(f"{path} was made by a different Drum Wizard version; train it again")
        return cls(d["model"], d["classes"], d.get("info"))


def resolve(classifier) -> "HitClassifier | None":
    """None -> the DRUMWIZARD_CLASSIFIER setting (if set); False/"" -> rules; a path or a HitClassifier -> that model."""
    if classifier is None:
        classifier = os.environ.get("DRUMWIZARD_CLASSIFIER") or None
    if not classifier:
        return None
    return classifier if isinstance(classifier, HitClassifier) else HitClassifier.load(classifier)


def new_model():
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                  random_state=0, n_jobs=1)


def load_audio(truth, full: bool = False) -> tuple[np.ndarray, int]:
    from .stems import load_drum_stem, separate_drums
    src, is_stem = truth.audio_for(full)
    return load_drum_stem(src) if is_stem else separate_drums(src)


def examples(y: np.ndarray, sr: int, truth_hits: list[Hit]) -> dict:
    """Pair the detector's onsets with the corrected hits. Returns {X, labels, rules, unreachable}."""
    from .evaluate import match
    segs = onset_segments(y, sr)
    det = [Hit(s / sr, "", v, s, e) for s, e, v in segs]
    pairs = dict((j, i) for i, j in match(truth_hits, det))
    labels = [truth_hits[pairs[j]].piece if j in pairs else NONE for j in range(len(det))]
    X = np.stack([hit_features(y[s:e], sr, v) for s, e, v in segs]) if segs else np.zeros((0, len(FEATURES)))
    rules = [classify_hit(y[s:e], sr) for s, e, _ in segs]
    return {"X": X, "labels": labels, "rules": rules, "unreachable": len(truth_hits) - len(pairs)}


def fit(X: np.ndarray, labels: list[str]) -> HitClassifier:
    labels = list(labels)
    if Counter(labels)[NONE] < MIN_NONE:   # too few deleted onsets to learn "none": keep every onset
        keep = [i for i, l in enumerate(labels) if l != NONE]
        X, labels = X[keep], [labels[i] for i in keep]
    if len(set(labels)) < 2:
        raise ValueError("need corrected hits of at least two different pieces to train")
    m = new_model().fit(X, labels)
    return HitClassifier(m, sorted(set(labels)))


def _acc(pred, labels) -> float:
    pairs = [(p, l) for p, l in zip(pred, labels) if l != NONE]
    return sum(p == l for p, l in pairs) / len(pairs) if pairs else 0.0


def train(truths: list, full: bool = False, log=print) -> tuple[HitClassifier, dict]:
    """Train on every truth file, and measure it against the rules without testing on training data:
    with 2+ songs, each song is held out in turn (train on the rest, run the full detection eval on it);
    with one song, 5-fold cross-validation over its hits (per-hit accuracy only)."""
    from .evaluate import evaluate
    songs = []
    for t in truths:
        y, sr = load_audio(t, full)
        ex = examples(y, sr, t.hits)
        songs.append({"name": str(t.source), "y": y, "sr": sr, "truth": t.hits, **ex})
        log(f"{t.source}: {len(t.hits)} corrected hits, {len(ex['labels'])} onsets, {ex['unreachable']} hits the detector never finds")
    X = np.concatenate([s["X"] for s in songs])
    labels = [l for s in songs for l in s["labels"]]
    groups = [i for i, s in enumerate(songs) for _ in s["labels"]]
    model = fit(X, labels)
    model.info = {"songs": [s["name"] for s in songs], "counts": dict(Counter(labels)), "top_layer": True}
    # The rule-based >6 kHz pass adds hats/cymbals stacked under other hits. Keep it only if, with this model, it
    # finds more of your corrected hits than it adds wrong ones.
    f1 = {}
    for top in (True, False):
        model.info["top_layer"] = top
        f1[top] = sum(evaluate(s["truth"], detect_hits(s["y"], s["sr"], model))["onset"]["f1"] for s in songs)
    model.info["top_layer"] = f1[True] >= f1[False]
    rep = {"counts": dict(Counter(labels)), "songs": len(songs), "top_layer": model.info["top_layer"],
           "rules_hit_accuracy": _acc([r for s in songs for r in s["rules"]], labels)}

    if len(songs) >= 2:
        per, cv_pred = [], [None] * len(labels)
        for k, s in enumerate(songs):
            idx = [i for i, g in enumerate(groups) if g != k]
            try:
                m = fit(X[idx], [labels[i] for i in idx])
            except ValueError:
                continue
            m.info["top_layer"] = model.info["top_layer"]
            own = [i for i, g in enumerate(groups) if g == k]
            if own:
                for i, p in zip(own, m.model.predict(X[own])):
                    cv_pred[i] = p
            rules = evaluate(s["truth"], detect_hits(s["y"], s["sr"]))
            learned = evaluate(s["truth"], detect_hits(s["y"], s["sr"], m))
            per.append({"song": s["name"], "rules": rules, "model": learned})
        rep["held_out"] = per
        done = [(p, l) for p, l in zip(cv_pred, labels) if p is not None]
        rep["model_hit_accuracy"] = _acc([p for p, _ in done], [l for _, l in done])
        rep["method"] = "leave-one-song-out"
    else:
        from sklearn.model_selection import StratifiedKFold
        lab = np.array(labels)
        counts = Counter(labels)
        folds = max(2, min(5, min(counts.values())))
        pred = np.empty(len(lab), dtype=object)
        try:
            for tr, te in StratifiedKFold(folds, shuffle=True, random_state=0).split(X, lab):
                pred[te] = fit(X[tr], list(lab[tr])).model.predict(X[te])
            rep["model_hit_accuracy"] = _acc(list(pred), labels)
        except ValueError:
            rep["model_hit_accuracy"] = None
        rep["method"] = f"{folds}-fold cross-validation over one song's hits"
    return model, rep


def format_train_report(rep: dict) -> str:
    lines = [f"Trained on {rep['songs']} song(s): " + ", ".join(f"{k} {v}" for k, v in sorted(rep["counts"].items())),
             f"High-band hat/cymbal pass: {'kept' if rep['top_layer'] else 'off (it added more wrong hits than right ones on your songs)'}",
             f"Measured by {rep['method']} (never on the hits a model was trained on):"]
    mh = rep.get("model_hit_accuracy")
    lines.append(f"  right piece per detected onset:  rules {rep['rules_hit_accuracy']:.1%}   model "
                 + (f"{mh:.1%}" if mh is not None else "n/a (too few hits per piece)"))
    for p in rep.get("held_out", []):
        r, m = p["rules"], p["model"]
        lines.append(f"  {Path(p['song']).parent.name or p['song']}: macro F1 rules {r['macro_f1']:.2f} -> model {m['macro_f1']:.2f}, "
                     f"onset F1 {r['onset']['f1']:.2f} -> {m['onset']['f1']:.2f}")
        for piece in sorted(set(r["pieces"]) | set(m["pieces"])):
            rf = r["pieces"].get(piece, {}).get("f1", 0.0)
            mf = m["pieces"].get(piece, {}).get("f1", 0.0)
            lines.append(f"      {piece:14} F1 {rf:.2f} -> {mf:.2f}")
    if rep["songs"] < 2:
        lines.append("  Save a second corrected song to get a held-out detection eval (precision/recall/F1 per piece).")
    return "\n".join(lines)
