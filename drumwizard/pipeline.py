from dataclasses import asdict
from pathlib import Path

import soundfile as sf

from .export import write_samples
from .pieces import detect_hits
from .tempo import detect_tempo
from .stems import load_drum_stem, separate_drums


def run_pipeline(src: str | Path, out: str | Path, is_stem: bool = False, drumsep: bool = False) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    y, sr = load_drum_stem(src) if is_stem else separate_drums(src)
    sf.write(str(out / "drums.wav"), y, sr)
    if drumsep:   # per-piece stems from DrumSep: hits and one-shot samples come from the clean stems
        from .drumsep import separate_and_detect
        hits, sources = separate_and_detect(out / "drums.wav", out / "stems")
    else:
        hits, sources = detect_hits(y, sr), None
    bpm, tmap = detect_tempo(y, sr)
    write_samples(y, sr, hits, out / "samples", sources)
    return {"bpm": bpm, "tempo_map": tmap.to_dict(), "duration": len(y) / sr, "drumsep": drumsep,
            "hits": [asdict(h) for h in hits]}
