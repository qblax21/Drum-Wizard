"""Evaluation of detection against corrected hits (synthetic audio, no models)."""
import json

import numpy as np
import soundfile as sf

from drumwizard.cli import main
from drumwizard.evaluate import evaluate, format_report, match
from drumwizard.export import write_midi
from drumwizard.pieces import Hit
from drumwizard.truth import load_truth, save_example
from test_pipeline import SR, _hit


def H(t, piece="kick"):
    return Hit(t, piece, 90, -1, -1)


def test_match_is_one_to_one_nearest_first_within_tolerance():
    truth = [H(1.000), H(1.030)]
    pred = [H(1.012), H(1.045), H(2.0)]
    assert match(truth, pred, 0.02) == [(0, 0), (1, 1)]
    assert match([H(1.0)], [H(1.021)], 0.02) == []                    # just outside +-20 ms
    assert match([H(1.0)], [H(1.020)], 0.02) == [(0, 0)]              # exactly on the edge counts
    assert match([H(1.0)], [H(0.99), H(1.005)], 0.02) == [(0, 1)]     # the closer one wins


def test_perfect_detection_scores_one():
    t = [H(0.5, "kick"), H(1.0, "snare"), H(1.5, "hihat_closed")]
    r = evaluate(t, [H(h.time + 0.005, h.piece) for h in t])
    assert r["onset"]["f1"] == 1.0 and r["macro_f1"] == 1.0 and r["confusions"] == []
    assert all(v["precision"] == v["recall"] == 1.0 for v in r["pieces"].values())


def test_precision_recall_f1_per_piece_and_confusions():
    truth = [H(0.5, "kick"), H(1.0, "kick"), H(1.5, "snare"), H(2.0, "snare"), H(2.5, "hihat_closed")]
    pred = [H(0.5, "kick"),                 # right
            H(1.0, "snare"),                # kick heard as snare
            H(1.5, "snare"),                # right
            # snare at 2.0 missed
            H(2.5, "hihat_closed"), H(3.0, "hihat_closed")]   # right + one extra
    r = evaluate(truth, pred)
    k, s, h = r["pieces"]["kick"], r["pieces"]["snare"], r["pieces"]["hihat_closed"]
    assert (k["tp"], k["fp"], k["fn"]) == (1, 0, 1) and k["precision"] == 1.0 and k["recall"] == 0.5
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 1) and s["precision"] == s["recall"] == 0.5
    assert (h["tp"], h["fp"], h["fn"]) == (1, 1, 0) and h["recall"] == 1.0
    assert abs(k["f1"] - 2 / 3) < 1e-9
    assert r["confusions"] == [{"true": "kick", "detected_as": "snare", "count": 1}]
    assert r["onset"]["tp"] == 4 and r["onset"]["fp"] == 1 and r["onset"]["fn"] == 1   # onsets ignore the piece
    assert r["piece_accuracy"] == 3 / 4
    txt = format_report(r)
    assert "kick -> snare x1" in txt and "hihat_closed" in txt


def test_a_miss_is_not_a_confusion():
    r = evaluate([H(1.0, "kick")], [])
    assert r["confusions"] == [] and r["pieces"]["kick"]["recall"] == 0.0 and r["matrix"]["kick|(missed)"] == 1


def test_truth_loads_json_and_midi(tmp_path):
    hits = [Hit(0.5, "kick", 100, 10, 20), Hit(1.0, "snare", 80, 30, 40), Hit(1.5, "tom", 90, 50, 60, 2), Hit(2.0, "hihat_open", 70, 1, 2)]
    (tmp_path / "t.json").write_text(json.dumps({"audio": "a.wav", "hits": [h.__dict__ for h in hits]}))
    t = load_truth(tmp_path / "t.json")
    assert [(h.time, h.piece, h.variant) for h in t.hits] == [(0.5, "kick", 0), (1.0, "snare", 0), (1.5, "tom", 2), (2.0, "hihat_open", 0)]
    assert t.audio == tmp_path / "a.wav"
    (tmp_path / "bare.json").write_text(json.dumps([h.__dict__ for h in hits]))
    assert len(load_truth(tmp_path / "bare.json").hits) == 4
    write_midi(hits, tmp_path / "t.mid", bpm=120)
    m = load_truth(tmp_path / "t.mid")
    assert [h.piece for h in m.hits] == ["kick", "snare", "tom", "hihat_open"]
    assert all(abs(a.time - b.time) < 0.01 for a, b in zip(m.hits, hits))


def _song(tmp_path):
    y = np.zeros(SR * 4, dtype=np.float32)
    truth = []
    for i, k in enumerate(["kick", "hat", "snare", "hat"] * 2):
        s = int(i * 0.5 * SR)
        h = _hit(k)
        y[s:s + len(h)] += h.astype(np.float32)
        truth.append(Hit(i * 0.5, {"hat": "hihat_closed"}.get(k, k), 100, s, s + len(h)))
    sf.write(tmp_path / "d.wav", y, SR)
    return truth


def test_eval_command_scores_a_synthetic_song(tmp_path, capsys):
    truth = _song(tmp_path)
    (tmp_path / "truth.json").write_text(json.dumps({"stem": "d.wav", "hits": [h.__dict__ for h in truth]}))
    r = main(["eval", str(tmp_path / "truth.json"), "--json", str(tmp_path / "r.json")])
    out = capsys.readouterr().out
    assert r["onset"]["f1"] > 0.95 and r["pieces"]["kick"]["f1"] > 0.9 and "macro F1" in out
    assert json.loads((tmp_path / "r.json").read_text())["n_true"] == 8


def test_eval_notices_a_corrected_label(tmp_path):
    truth = _song(tmp_path)
    truth[2].piece = "tom"          # the user says the first snare was really a tom
    (tmp_path / "truth.json").write_text(json.dumps({"stem": "d.wav", "hits": [h.__dict__ for h in truth]}))
    r = main(["eval", str(tmp_path / "truth.json")])
    assert {"true": "tom", "detected_as": "snare", "count": 1} in r["confusions"]


def test_save_example_keeps_audio_stem_and_hits(tmp_path):
    job = tmp_path / "job1"
    (job / "out").mkdir(parents=True)
    (job / "input.mp3").write_bytes(b"song")
    (job / "out" / "drums.wav").write_bytes(b"stem")
    p = save_example(job, {"name": "My Song.mp3"}, [H(1.0, "kick")], root=tmp_path / "training")
    t = load_truth(p)
    assert p.parent.name == "My_Song" and t.audio.read_bytes() == b"song" and t.stem.read_bytes() == b"stem" and t.hits[0].piece == "kick"
    assert save_example(job, {"name": "My Song.mp3"}, [], root=tmp_path / "training").parent.name == "My_Song_2"
