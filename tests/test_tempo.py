"""Tempo detection, tempo map in the MIDI file, and MIDI-only quantizing."""
import io

import mido
import numpy as np
import pytest
import soundfile as sf

from drumwizard.cli import main
from drumwizard.export import write_midi
from drumwizard.pieces import Hit
from drumwizard.tempo import Quantize, TempoMap, build_map, detect_tempo
from test_pipeline import SR, _hit
from test_server import PORT, _make_job, _midi_times, _post, _serve


def _clicks(times, n):
    y = np.zeros(n, dtype=np.float32)
    k = _hit("kick")
    for t in times:
        s = int(t * SR)
        y[s:s + len(k)] += k[: n - s].astype(np.float32)
    return y


def _read(path_or_bytes):
    mid = mido.MidiFile(file=io.BytesIO(path_or_bytes)) if isinstance(path_or_bytes, bytes) else mido.MidiFile(path_or_bytes)
    t, notes, tempos = 0, [], []
    for m in mid.tracks[0]:
        t += m.time
        if m.type == "note_on":
            notes.append((t, m.note, m.velocity))
        elif m.type == "set_tempo":
            tempos.append((t, mido.tempo2bpm(m.tempo)))
    return notes, tempos


def _seconds(tick, tempos):
    """tick -> seconds through the file's own tempo events"""
    sec, last_t, bpm = 0.0, 0, tempos[0][1]
    for t, b in tempos:
        if t > tick:
            break
        sec += (t - last_t) / 480 * 60 / bpm
        last_t, bpm = t, b
    return sec + (tick - last_t) / 480 * 60 / bpm


def test_detects_the_tempo_of_a_click_track():
    y = _clicks(np.arange(0, 14, 0.5), SR * 15)   # 120 bpm
    bpm, tmap = detect_tempo(y, SR)
    assert abs(bpm - 120) < 3
    assert len(tmap.segments) <= 3 and all(abs(b - 120) < 6 for _, b in tmap.segments[1:])


def test_tempo_map_follows_a_tempo_change():
    beats = np.concatenate([np.arange(0, 10, 0.6), 10 + np.arange(0, 10, 0.4)])   # 100 bpm, then 150 bpm
    tmap = build_map(beats, 120)
    bpms = [b for _, b in tmap.segments]
    assert min(bpms) < 105 and max(bpms) > 145 and len(bpms) < 12


def test_first_beat_lands_on_a_whole_beat():
    beats = 0.37 + np.arange(0, 20, 0.5)   # 120 bpm but the first beat is 0.37 s in
    tmap = build_map(beats, 120)
    t = tmap.ticks(0.37)
    assert abs(t - round(t / 480) * 480) < 1 and tmap.anchor == 0


def test_midi_notes_keep_their_real_time_through_the_tempo_map(tmp_path):
    beats = np.concatenate([np.arange(0.4, 8, 0.6), 8 + np.arange(0, 8, 0.4)])
    tmap = build_map(beats, 120)
    assert len(tmap.segments) > 1
    hits = [Hit(t, "kick", 90, 0, 0) for t in (0.1, 1.234, 5.5, 9.77, 12.0)]
    write_midi(hits, tmp_path / "a.mid", 120, tempo_map=tmap)
    notes, tempos = _read(tmp_path / "a.mid")
    assert len(tempos) == len(tmap.segments)
    for (tick, _, _), h in zip(notes, hits):
        assert abs(_seconds(tick, tempos) - h.time) < 0.003


def test_default_midi_is_one_constant_tempo(tmp_path):
    write_midi([Hit(1.0, "kick", 90, 0, 0)], tmp_path / "a.mid", 100)
    notes, tempos = _read(tmp_path / "a.mid")
    assert tempos == [(0, pytest.approx(100, abs=0.01))] and notes[0][0] == round(1.0 * 100 / 60 * 480)


JITTER = [0.0, 0.013, -0.011, 0.02, -0.017, 0.006, -0.004, 0.009]


def _jittered(n=8):
    """16th notes at 120 bpm (0.125 s) with timing error"""
    return [Hit(0.5 + i * 0.125 + JITTER[i % 8], "snare", 80, 0, 0) for i in range(n)]


def test_quantize_to_16ths_full_strength(tmp_path):
    hits = _jittered()
    write_midi(hits, tmp_path / "q.mid", 120, quantize=Quantize(16, 100))
    ticks = [t for t, _, _ in _read(tmp_path / "q.mid")[0]]
    assert all(t % 120 == 0 for t in ticks) and ticks == [480 + i * 120 for i in range(8)]


def test_quantize_to_32nds_and_partial_strength(tmp_path):
    hits = [Hit(0.5 + 0.0156 * 3 + 0.004, "snare", 80, 0, 0)]   # a bit off a 1/32 (62.5 ms) line
    write_midi(hits, tmp_path / "a.mid", 120, quantize=Quantize(32, 100))
    assert _read(tmp_path / "a.mid")[0][0][0] % 60 == 0
    raw = round(hits[0].time * 120 / 60 * 480)
    write_midi(hits, tmp_path / "b.mid", 120, quantize=Quantize(16, 50))
    full = _read(tmp_path / "a.mid")[0][0][0]
    half = _read(tmp_path / "b.mid")[0][0][0]
    write_midi(hits, tmp_path / "c.mid", 120, quantize=Quantize(16, 0))
    assert _read(tmp_path / "c.mid")[0][0][0] == raw      # strength 0: untouched
    assert half % 120 != 0 or half == raw                  # halfway, not on the grid unless it was already
    q16 = Quantize(16, 100).apply(raw)
    assert abs(half - (raw + q16) / 2) <= 1 and full % 60 == 0


def test_quantize_never_touches_hits_or_samples(tmp_path):
    hits = _jittered()
    before = [(h.time, h.start, h.end) for h in hits]
    write_midi(hits, tmp_path / "q.mid", 120, quantize=Quantize(16, 100))
    assert [(h.time, h.start, h.end) for h in hits] == before


def test_quantized_hits_that_collide_keep_the_louder(tmp_path):
    hits = [Hit(1.000, "kick", 60, 0, 0), Hit(1.020, "kick", 110, 0, 0)]   # both snap to the same 1/16 line
    write_midi(hits, tmp_path / "q.mid", 120, quantize=Quantize(16, 100))
    notes = _read(tmp_path / "q.mid")[0]
    assert len(notes) == 1 and notes[0][2] == 110


def test_quantize_off_is_the_default(tmp_path):
    hits = _jittered()
    write_midi(hits, tmp_path / "a.mid", 120)
    ticks = [t for t, _, _ in _read(tmp_path / "a.mid")[0]]
    assert any(t % 120 for t in ticks)


def test_bad_quantize_settings_are_rejected():
    with pytest.raises(ValueError):
        Quantize(8, 100)
    assert Quantize(16, 250).strength == 100 and Quantize(16, -5).strength == 0


def test_cli_quantize_flag_snaps_the_midi_but_not_the_samples(tmp_path):
    y = _clicks([0.5 + i * 0.5 + JITTER[i % 8] for i in range(8)], SR * 6)
    sf.write(tmp_path / "d.wav", y, SR)
    main([str(tmp_path / "d.wav"), "--stem", "-o", str(tmp_path / "plain")])
    main([str(tmp_path / "d.wav"), "--stem", "--quantize", "16", "--strength", "100", "-o", str(tmp_path / "q")])
    plain, _ = _read(tmp_path / "plain" / "drums.mid")
    quant, tempos = _read(tmp_path / "q" / "drums.mid")
    assert quant and all(t % 120 == 0 for t, _, _ in quant) and any(t % 120 for t, _, _ in plain)
    a, _ = sf.read(str(tmp_path / "plain" / "samples" / "kick.wav"))
    b, _ = sf.read(str(tmp_path / "q" / "samples" / "kick.wav"))
    assert np.array_equal(a, b)


def test_server_midi_endpoint_quantizes_and_validates(tmp_path):
    with _serve(PORT + 10) as base:
        jid, j = _make_job(base, tmp_path)
        assert j["tempo_map"]["segments"] and j["bpm"] > 0
        hits = [dict(h, time=h["time"] + 0.013) for h in j["hits"]]
        data = _post(f"{base}/api/jobs/{jid}/midi", {"notes": {}, "hits": hits, "quantize": {"grid": 16, "strength": 100}}).read()
        notes, _ = _read(data)
        assert notes and all(t % 120 == 0 for t, _, _ in notes)
        raw = _read(_post(f"{base}/api/jobs/{jid}/midi", {"notes": {}, "hits": hits}).read())[0]
        assert any(t % 120 for t, _, _ in raw)
        import urllib.error
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(f"{base}/api/jobs/{jid}/midi", {"notes": {}, "quantize": {"grid": 7}})
        assert e.value.code == 422
