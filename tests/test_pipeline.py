import numpy as np
import mido
import soundfile as sf

from drumwizard.cli import main

SR = 44100


def _hit(kind, n=SR // 4):
    t = np.arange(n) / SR
    rng = np.random.default_rng(0)
    if kind == "kick":
        return np.sin(2 * np.pi * (50 + 80 * np.exp(-t * 40)) * t) * np.exp(-t * 18)
    if kind == "snare":
        return (0.6 * rng.standard_normal(n) * np.exp(-t * 20) + 0.5 * np.sin(2 * np.pi * 200 * t) * np.exp(-t * 25))
    return rng.standard_normal(n) * np.exp(-t * 80)  # closed hat


def test_synthetic_beat(tmp_path):
    y = np.zeros(SR * 4, dtype=np.float32)
    seq = ["kick", "hat", "snare", "hat"] * 2
    for i, k in enumerate(seq):
        s = int(i * 0.5 * SR)
        h = _hit(k)
        y[s:s + len(h)] += h.astype(np.float32)
    sf.write(tmp_path / "d.wav", y, SR)
    main([str(tmp_path / "d.wav"), "--stem", "-o", str(tmp_path / "o")])
    mid = mido.MidiFile(tmp_path / "o" / "drums.mid")
    notes = [m.note for m in mid.tracks[0] if m.type == "note_on"]
    assert notes == [36, 42, 38, 42] * 2
    assert (tmp_path / "o" / "samples" / "kick.wav").exists()


def test_pick_device_falls_back_to_cpu_with_a_message(capsys):
    from types import SimpleNamespace
    from drumwizard.stems import pick_device
    cpu_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), version=SimpleNamespace(cuda=None))
    assert pick_device(cpu_torch) == "cpu"
    assert "CUDA not available" in capsys.readouterr().out
    gpu_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True), version=SimpleNamespace(cuda="12.6"))
    assert pick_device(gpu_torch) == "cuda"


def _beat(tmp_path):
    y = np.zeros(SR * 4, dtype=np.float32)
    for i, k in enumerate(["kick", "hat", "snare", "hat"] * 2):
        s = int(i * 0.5 * SR)
        h = _hit(k)
        y[s:s + len(h)] += h.astype(np.float32)
    sf.write(tmp_path / "d.wav", y, SR)
    return tmp_path / "d.wav"


def test_pipeline_is_deterministic(tmp_path):
    from dataclasses import asdict
    from drumwizard.pipeline import run_pipeline
    src = _beat(tmp_path)
    a = run_pipeline(src, tmp_path / "a", is_stem=True)
    b = run_pipeline(src, tmp_path / "b", is_stem=True)
    assert a == b and a["hits"]
    assert (tmp_path / "a" / "samples" / "kick.wav").read_bytes() == (tmp_path / "b" / "samples" / "kick.wav").read_bytes()


def test_deterministic_context_fixes_the_shift_random_and_restores_state():
    """Demucs' `shifts` draws from Python's `random`; inside the context it must give the same numbers every time."""
    import random
    from types import SimpleNamespace
    from drumwizard.stems import deterministic
    cudnn = SimpleNamespace(deterministic=False, benchmark=True)
    torch = SimpleNamespace(backends=SimpleNamespace(cudnn=cudnn), manual_seed=lambda s: None)
    random.seed(123)
    before = random.getstate()
    with deterministic(torch):
        a = [random.randint(0, 22050) for _ in range(5)]
        assert cudnn.deterministic and not cudnn.benchmark
    with deterministic(torch):
        b = [random.randint(0, 22050) for _ in range(5)]
    assert a == b
    assert random.getstate() == before and cudnn.benchmark and not cudnn.deterministic
