"""In-house classifier trained on corrected hits (synthetic audio only)."""
import json

import numpy as np
import pytest
import soundfile as sf

from drumwizard.cli import main
from drumwizard.evaluate import evaluate
from drumwizard.learn import FEATURES, NONE, HitClassifier, examples, fit, hit_features, resolve, train
from drumwizard.pieces import Hit, detect_hits
from drumwizard.truth import load_truth

SR = 44100


def _kick(n, rng):
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 40)) * t) * np.exp(-t * 18)


def _snare(n, rng):
    t = np.arange(n) / SR
    return 0.6 * rng.standard_normal(n) * np.exp(-t * 20) + 0.5 * np.sin(2 * np.pi * 200 * t) * np.exp(-t * 25)


def _hat(n, rng):
    t = np.arange(n) / SR
    return rng.standard_normal(n) * np.exp(-t * 80)


def _click(n, rng):
    t = np.arange(n) / SR
    return 0.25 * np.sin(2 * np.pi * 3000 * t) * np.exp(-t * 300)


def song(folder, seed, bars=4):
    """kick / hat / snare / hat beats, plus a click after each kick. The "user" corrected it: the snare is really
    a rimshot they file under "tom" (rules say snare), and the clicks are not hits (deleted)."""
    rng = np.random.default_rng(seed)
    step = 0.4
    n = int(SR * step * 4 * bars + SR)
    y = np.zeros(n, np.float32)
    truth = []
    for i in range(4 * bars):
        kind = ["kick", "hat", "snare", "hat"][i % 4]
        s = int(i * step * SR)
        g = 0.6 + 0.4 * rng.random()
        y[s:s + SR // 4] += (g * {"kick": _kick, "hat": _hat, "snare": _snare}[kind](SR // 4, rng)).astype(np.float32)
        truth.append(Hit(i * step, {"kick": "kick", "hat": "hihat_closed", "snare": "tom"}[kind], 100, -1, -1))
        if kind == "kick":
            c = s + int(0.2 * SR)
            y[c:c + SR // 20] += _click(SR // 20, rng).astype(np.float32)
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(folder / "drums.wav", y, SR)
    (folder / "truth.json").write_text(json.dumps({"stem": "drums.wav", "hits": [h.__dict__ for h in truth]}))
    return folder / "truth.json"


def test_features_have_a_fixed_length_and_are_finite():
    rng = np.random.default_rng(0)
    for seg in (_kick(SR // 4, rng), _hat(100, rng), np.zeros(10)):
        f = hit_features(np.asarray(seg, np.float32), SR, 90)
        assert f.shape == (len(FEATURES),) and np.all(np.isfinite(f))


def test_examples_pair_onsets_with_corrected_hits_and_mark_deleted_onsets(tmp_path):
    t = load_truth(song(tmp_path / "a", 1))
    y, sr = sf.read(t.stem, dtype="float32")
    ex = examples(y, sr, t.hits)
    assert ex["X"].shape == (len(ex["labels"]), len(FEATURES))
    c = {k: ex["labels"].count(k) for k in set(ex["labels"])}
    assert c["tom"] == 4 and c["kick"] == 4 and c["hihat_closed"] == 8 and c[NONE] == 4
    assert ex["unreachable"] == 0
    assert ex["rules"][ex["labels"].index("tom")] == "snare"   # what the rules call it


def test_model_learns_the_corrections_and_beats_the_rules_on_a_held_out_song(tmp_path):
    truths = [load_truth(song(tmp_path / f"s{i}", i)) for i in range(3)]
    model, rep = train(truths, log=lambda *_: None)
    assert rep["method"] == "leave-one-song-out" and len(rep["held_out"]) == 3
    assert rep["model_hit_accuracy"] > 0.95 and rep["rules_hit_accuracy"] < 0.8
    for p in rep["held_out"]:
        assert p["model"]["pieces"]["tom"]["f1"] > 0.9 and p["rules"]["pieces"]["tom"]["f1"] == 0.0
        assert p["model"]["macro_f1"] > p["rules"]["macro_f1"]
        assert p["model"]["onset"]["precision"] > p["rules"]["onset"]["precision"]   # the clicks are dropped
    # a new song it never saw
    t = load_truth(song(tmp_path / "new", 99))
    y, sr = sf.read(t.stem, dtype="float32")
    r = evaluate(t.hits, detect_hits(y, sr, model))
    assert r["macro_f1"] > 0.9


def test_one_song_uses_cross_validation(tmp_path):
    _, rep = train([load_truth(song(tmp_path / "a", 1, bars=8))], log=lambda *_: None)
    assert "cross-validation" in rep["method"] and "held_out" not in rep and rep["model_hit_accuracy"] > 0.9


def test_fit_needs_two_pieces_and_skips_none_when_rare():
    X = np.random.default_rng(0).random((10, len(FEATURES)))
    with pytest.raises(ValueError):
        fit(X, ["kick"] * 10)
    m = fit(X, ["kick"] * 4 + ["snare"] * 4 + [NONE] * 2)   # 2 deleted onsets: too few to learn "none"
    assert m.classes == ["kick", "snare"]


def test_save_load_and_the_setting(tmp_path, monkeypatch):
    model, _ = train([load_truth(song(tmp_path / "a", 1))], log=lambda *_: None)
    model.save(tmp_path / "m.joblib")
    loaded = HitClassifier.load(tmp_path / "m.joblib")
    seg = [_kick(SR // 4, np.random.default_rng(0)).astype(np.float32)]
    assert loaded.predict(seg, SR) == model.predict(seg, SR) == ["kick"]
    monkeypatch.delenv("DRUMWIZARD_CLASSIFIER", raising=False)
    assert resolve(None) is None
    monkeypatch.setenv("DRUMWIZARD_CLASSIFIER", str(tmp_path / "m.joblib"))
    assert isinstance(resolve(None), HitClassifier) and resolve(False) is None


def test_train_and_eval_commands(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("DRUMWIZARD_CLASSIFIER", raising=False)
    for i in range(2):
        song(tmp_path / "training" / f"s{i}", i)
    rep = main(["train", str(tmp_path / "training"), "-o", str(tmp_path / "m.joblib")])
    out = capsys.readouterr().out
    assert rep["songs"] == 2 and "macro F1 rules" in out and (tmp_path / "m.joblib").exists()
    t = song(tmp_path / "test", 7)
    rules = main(["eval", str(t)])
    learned = main(["eval", str(t), "--classifier", str(tmp_path / "m.joblib")])
    assert learned["macro_f1"] > rules["macro_f1"]
    # the pipeline (CLI / web UI) picks it up from the setting, in place of the rules
    monkeypatch.setenv("DRUMWIZARD_CLASSIFIER", str(tmp_path / "m.joblib"))
    main([str(tmp_path / "test" / "drums.wav"), "--stem", "-o", str(tmp_path / "o")])
    assert "tom" in capsys.readouterr().out
