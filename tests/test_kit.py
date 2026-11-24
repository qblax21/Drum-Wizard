"""Velocity-layer + round-robin kit export and its .sfz."""
import io
import re
import zipfile

import numpy as np
import soundfile as sf

from drumwizard.cli import main
from drumwizard.export import write_samples
from drumwizard.kit import write_kit
from drumwizard.pieces import Hit
from test_pipeline import SR, _hit
from test_server import PORT, _make_job, _post, _serve


def _clip(spec, gap=0.6):
    """spec = [(piece, velocity, variant)] -> (audio, hits): one hit every `gap` s, loudness follows velocity."""
    n = int(len(spec) * gap * SR) + SR
    y = np.zeros(n, dtype=np.float32)
    hits = []
    for i, (piece, vel, variant) in enumerate(spec):
        s = int(i * gap * SR)
        h = _hit({"kick": "kick", "snare": "snare"}.get(piece, "hat"))
        y[s:s + len(h)] += (h * vel / 127).astype(np.float32)
        hits.append(Hit(s / SR, piece, vel, s, min(s + int(gap * SR), n), variant))
    return y, hits


def _regions(sfz):
    out = []
    for ln in sfz.splitlines():
        if ln.startswith("<region>"):
            out.append({k: v for k, v in re.findall(r"(\w+)=(\S+)", ln)})
    return out


def test_three_velocity_layers_with_round_robin(tmp_path):
    y, hits = _clip([("kick", v, 0) for v in range(30, 126, 8)])   # 12 kicks, soft to hard
    regions = write_kit(y, SR, hits, tmp_path)
    assert list(regions) == [36]
    regs = regions[36]
    assert {r["layer"] for r in regs} == {"soft", "med", "hard"}
    assert max(r["seq_length"] for r in regs) == 3 and len(regs) == 9
    for r in regs:
        assert (tmp_path / r["sample"]).exists()
    # velocity ranges tile 1..127 once for every sequence position
    for pos in (1, 2, 3):
        spans = sorted((r["lovel"], r["hivel"]) for r in regs if r["seq_position"] == pos)
        assert spans[0][0] == 1 and spans[-1][1] == 127
        assert all(b[0] == a[1] + 1 for a, b in zip(spans, spans[1:]))
    # louder layer = louder source hit (the samples are peak-normalised, but the picked hits differ)
    soft = [r for r in regs if r["layer"] == "soft"][0]
    hard = [r for r in regs if r["layer"] == "hard"][0]
    assert soft["hivel"] < hard["lovel"]


def test_sfz_text_is_valid_and_points_at_real_files(tmp_path):
    y, hits = _clip([("kick", v, 0) for v in range(30, 126, 8)] + [("snare", 60 + 10 * i, 0) for i in range(6)])
    write_kit(y, SR, hits, tmp_path)
    sfz = (tmp_path / "kit.sfz").read_text(encoding="utf-8")
    assert "<group> key=36" in sfz and "<group> key=38" in sfz and "loop_mode=one_shot" in sfz
    for r in _regions(sfz):
        assert (tmp_path / r["sample"]).exists() and 1 <= int(r["lovel"]) <= int(r["hivel"]) <= 127
        data, sr = sf.read(str(tmp_path / r["sample"]))
        assert sr == SR and 0.5 < np.abs(data).max() <= 1.0


def test_same_velocity_hits_make_one_layer(tmp_path):
    y, hits = _clip([("kick", 100, 0)] * 6)
    regs = write_kit(y, SR, hits, tmp_path)[36]
    assert {r["layer"] for r in regs} == {"all"} and (regs[0]["lovel"], regs[0]["hivel"]) == (1, 127)


def test_few_hits_still_give_a_sample_per_note(tmp_path):
    y, hits = _clip([("kick", 80, 0), ("snare", 90, 0)])
    regions = write_kit(y, SR, hits, tmp_path)
    assert set(regions) == {36, 38} and all(len(r) == 1 for r in regions.values())
    assert "seq_length" not in (tmp_path / "kit.sfz").read_text()


def test_stacked_hits_are_not_used_when_clean_ones_exist():
    from drumwizard.export import slice_cutter
    from drumwizard.kit import plan_layers
    y, hits = _clip([("kick", 40 + 10 * i, 0) for i in range(8)])
    s = hits[3].start   # a snare lands on kick #3
    h = _hit("snare"); y[s:s + len(h)] += (h * 0.9).astype(np.float32)
    hits.append(Hit(s / SR, "snare", 100, s, s + SR // 2))
    room, _ = slice_cutter(y, SR, hits)
    assert room[3][0] and not room[2][0]
    kicks = hits[:8]
    layers = plan_layers(kicks, room[:8], lambda j: 0.0, SR)
    used = {i for layer in layers for i in layer["members"]}
    assert 3 not in used and len(used) == 7


def test_notes_follow_the_midi_mapping(tmp_path):
    spec = [("kick", 80, 0)] * 3 + [("cymbal", 80, 0)] * 3 + [("cymbal", 80, 2)] * 3 + [("ride", 80, 0)] * 3 + [("tom", 80, 1)] * 3
    y, hits = _clip(spec)
    split = {"cymbal_0": 49, "cymbal_1": 57, "cymbal_2": 51}   # the UI's split-cymbals mapping; 51 collides with the ride
    regions = write_kit(y, SR, hits, tmp_path, notes={**__import__("drumwizard.gm", fromlist=["GM_NOTES"]).GM_NOTES, **split})
    assert set(regions) == {36, 49, 52, 51, 43}   # ride keeps 51, cymbal_2 moved to 52, tom_1 -> 43
    pooled = write_kit(y, SR, hits, tmp_path / "p")
    assert set(pooled) == {36, 49, 51, 43}   # not split: all cymbals share note 49


def test_hat_choke_groups(tmp_path):
    spec = [("hihat_closed", 60 + 5 * i, 0) for i in range(6)] + [("hihat_open", 80, 0)] * 3
    y, hits = _clip(spec)
    write_kit(y, SR, hits, tmp_path)
    sfz = (tmp_path / "kit.sfz").read_text()
    assert "<group> key=42 group=1" in sfz and "<group> key=46 group=2 off_by=1" in sfz


def test_default_export_is_still_one_sample_per_piece(tmp_path):
    y, hits = _clip([("kick", v, 0) for v in range(30, 126, 8)])
    paths = write_samples(y, SR, hits, tmp_path)
    assert list(paths) == ["kick"] and len(list(tmp_path.glob("*.wav"))) == 1


def test_cli_layers_flag(tmp_path):
    y = np.zeros(SR * 8, dtype=np.float32)
    for i in range(12):
        h = _hit("kick"); s = int(i * 0.6 * SR); y[s:s + len(h)] += (h * (0.2 + 0.07 * i)).astype(np.float32)
    sf.write(tmp_path / "d.wav", y, SR)
    main([str(tmp_path / "d.wav"), "--stem", "--layers", "-o", str(tmp_path / "o")])
    assert (tmp_path / "o" / "kit" / "kit.sfz").exists() and list((tmp_path / "o" / "kit" / "samples").glob("kick_*.wav"))
    main([str(tmp_path / "d.wav"), "--stem", "-o", str(tmp_path / "plain")])
    assert not (tmp_path / "plain" / "kit").exists()


def test_kit_endpoint_returns_a_zip_with_the_sfz(tmp_path):
    with _serve(PORT + 9) as base:
        jid, j = _make_job(base, tmp_path)
        data = _post(f"{base}/api/jobs/{jid}/kit", {"notes": {}}).read()
        z = zipfile.ZipFile(io.BytesIO(data))
        names = z.namelist()
        assert "kit.sfz" in names and any(n.startswith("samples/kick") for n in names)
        sfz = z.read("kit.sfz").decode()
        assert "key=36" in sfz and "key=38" in sfz
