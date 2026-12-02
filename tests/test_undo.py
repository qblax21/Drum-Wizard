"""Undo/redo is the client re-sending an earlier hit list: the server must cut the same slices, samples and MIDI again."""
import json
import urllib.request

from test_pipeline import SR
from test_server import PORT, _make_job, _post, _serve


def _samples(base, jid, hits):
    return json.load(_post(f"{base}/api/jobs/{jid}/samples", {"hits": hits}))


def _wav(base, jid, piece):
    return urllib.request.urlopen(f"{base}/api/jobs/{jid}/samples/{piece}.wav").read()


def _midi(base, jid, hits):
    return _post(f"{base}/api/jobs/{jid}/midi", {"notes": {}, "hits": hits}).read()


def test_undo_then_redo_gives_back_the_same_slices_samples_and_midi(tmp_path):
    with _serve(PORT + 11) as base:
        jid, j = _make_job(base, tmp_path)
        original = [dict(h) for h in j["hits"]]
        a = _samples(base, jid, original)
        wav_a, mid_a = _wav(base, jid, "kick"), _midi(base, jid, original)

        # edit: a new snare lands inside the first kick's slice, and the first hat is moved
        edited = [dict(h) for h in original]
        edited.append({"time": 0.1, "piece": "snare", "velocity": 120, "variant": 0, "start": -1, "end": -1})
        edited[1]["time"] += 0.03
        b = _samples(base, jid, edited)
        assert b["hits"][0]["end"] == round(0.1 * SR)   # the kick's slice is cut where the snare begins
        assert b["hits"] != a["hits"] and _midi(base, jid, edited) != mid_a

        # undo: the original list again -> exactly the original slices, kick sample and MIDI
        c = _samples(base, jid, original)
        assert c["hits"] == a["hits"] and c["pieces"] == a["pieces"]
        assert c["hits"][0]["end"] == a["hits"][0]["end"] > round(0.1 * SR)
        assert _wav(base, jid, "kick") == wav_a
        assert _midi(base, jid, original) == mid_a

        # redo: the edited list again -> the same result as the first time
        d = _samples(base, jid, edited)
        assert d["hits"] == b["hits"]


def test_undo_of_a_delete_and_a_move_restores_slices(tmp_path):
    with _serve(PORT + 12) as base:
        jid, j = _make_job(base, tmp_path)
        original = [dict(h) for h in j["hits"]]
        a = _samples(base, jid, original)["hits"]
        moved = [dict(h) for h in original]
        moved[2]["time"] = moved[1]["time"] + 0.02            # snare dragged onto the hat
        deleted = [h for k, h in enumerate(original) if k != 0]
        assert _samples(base, jid, moved)["hits"] != a
        assert _samples(base, jid, deleted)["hits"] != a
        assert _samples(base, jid, original)["hits"] == a     # undo both steps


def test_save_truth_keeps_the_corrected_hits_with_the_audio(tmp_path, monkeypatch):
    from drumwizard.truth import load_truth
    monkeypatch.setenv("DRUMWIZARD_TRAINING", str(tmp_path / "training"))
    with _serve(PORT + 13) as base:
        jid, j = _make_job(base, tmp_path)
        hits = [dict(h) for h in j["hits"]][:3]
        hits[0]["piece"] = "tom"
        d = json.load(_post(f"{base}/api/jobs/{jid}/truth", {"hits": hits}))
    t = load_truth(d["path"])
    assert d["hits"] == 3 and t.hits[0].piece == "tom" and t.stem.exists() and t.audio.exists()
