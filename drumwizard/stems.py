"""Stage 1: isolate the drum stem from a full mix using Demucs."""
import contextlib
import logging
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
log = logging.getLogger("drumwizard")
LAST_STATS: dict = {}   # device, seconds, peak_vram_mb, audio_seconds of the latest separate_drums run


def pick_device(torch) -> str:
    """'cuda' when torch sees a GPU, else 'cpu' with a clear message on why (slow: minutes per song)."""
    if torch.cuda.is_available():
        return "cuda"
    why = "this torch build has no CUDA support (CPU-only wheel)" if torch.version.cuda is None else "no usable NVIDIA GPU/driver found"
    log.warning("CUDA is not available (%s): running Demucs on the CPU, which is much slower.", why)
    print(f"[drumwizard] WARNING: CUDA not available ({why}); Demucs runs on the CPU and will be slow.", flush=True)
    return "cpu"


SEED = 0


@contextlib.contextmanager
def deterministic(torch, seed: int = SEED):
    """Same input, same drum stem. Demucs' `shifts` option averages over a random time shift drawn from Python's
    `random` (the source of run-to-run differences), and GPU convolutions may pick different algorithms. Seed
    everything and force deterministic kernels; the caller's random state is put back afterwards."""
    state = random.getstate()
    cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        yield
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn
        random.setstate(state)


def separate_drums(song: str | Path, model: str = "htdemucs") -> tuple[np.ndarray, int]:
    """Return (mono drum audio, sample rate). Needs the `separation` extra."""
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.audio import AudioFile
        from demucs.pretrained import get_model
    except ImportError as e:
        raise RuntimeError("Install separation support: pip install 'drumwizard[separation]'") from e

    m = get_model(model)
    m.eval()
    wav = AudioFile(str(song)).read(streams=0, samplerate=m.samplerate, channels=m.audio_channels)
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / ref.std()
    device = pick_device(torch)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad(), deterministic(torch):
        out = apply_model(m, wav[None], device=device, split=True, progress=True)[0]
        if device == "cuda":
            torch.cuda.synchronize()
    LAST_STATS.clear()
    LAST_STATS.update(device=device, seconds=round(time.perf_counter() - t0, 2), audio_seconds=round(wav.shape[-1] / m.samplerate, 1),
                      gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                      peak_vram_mb=round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None)
    print(f"[drumwizard] Demucs {LAST_STATS}", flush=True)
    out = out * ref.std() + ref.mean()
    drums = out[m.sources.index("drums")].mean(0).cpu().numpy()
    return drums, m.samplerate


def load_drum_stem(path: str | Path) -> tuple[np.ndarray, int]:
    """Load an already-isolated drum stem (skips Demucs)."""
    y, sr = sf.read(str(path), always_2d=True)
    return y.mean(1).astype(np.float32), sr
