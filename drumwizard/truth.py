"""Corrected hit lists ("truth"): load them from JSON or MIDI, save them next to the audio they belong to.

A truth file is JSON: {"audio": "song.mp3", "stem": "drums.wav", "hits": [{time, piece, velocity, variant, ...}]}.
`audio` is the original song, `stem` (optional) the isolated drum stem the hits were made on; both are relative
to the JSON file's folder. A bare list of hits, or a saved job.json, also loads. A .mid file loads too (its notes
are mapped back to pieces; it carries no audio, so pass `--audio`).
"""
import json
import os
import re
import shutil
from dataclasses import asdict
from pathlib import Path

from .gm import CRASH_NOTES, RIDE_NOTES, TOM_NOTES
from .pieces import Hit

NOTE_PIECE = {35: "kick", 36: "kick", 37: "snare", 38: "snare", 40: "snare", 42: "hihat_closed", 44: "hihat_closed",
              46: "hihat_open", 49: "cymbal", 57: "cymbal", 52: "cymbal", 55: "cymbal", 51: "ride", 53: "ride", 59: "ride"}
NOTE_PIECE.update({n: "tom" for n in TOM_NOTES})
assert all(n in NOTE_PIECE for n in CRASH_NOTES + list(RIDE_NOTES))


def training_dir() -> Path:
    """Where saved training examples live (never expired, unlike jobs): DRUMWIZARD_TRAINING, else next to the jobs."""
    env = os.environ.get("DRUMWIZARD_TRAINING")
    if env:
        return Path(env)
    from .jobs import data_dir
    return data_dir().parent / "training"


class Truth:
    def __init__(self, hits: list[Hit], audio: Path | None = None, stem: Path | None = None, source: Path | None = None):
        self.hits, self.audio, self.stem, self.source = hits, audio, stem, source

    def audio_for(self, full: bool = False) -> tuple[Path, bool]:
        """(file to run on, is_stem). The saved stem is used when there is one, unless `full` asks for the whole song."""
        if self.stem and not full and self.stem.exists():
            return self.stem, True
        if self.audio and self.audio.exists():
            return self.audio, False
        raise FileNotFoundError(f"audio for {self.source} not found: {self.stem or self.audio} (pass --audio)")


def _hit(d: dict) -> Hit:
    return Hit(float(d["time"]), str(d["piece"]), int(d.get("velocity", 90)), int(d.get("start", -1)),
               int(d.get("end", -1)), int(d.get("variant", 0)))


def _midi_hits(path: Path) -> list[Hit]:
    import mido
    hits, t = [], 0.0
    for msg in mido.MidiFile(str(path)):   # iterating yields delta times in seconds, tempo map applied
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and msg.note in NOTE_PIECE:
            piece = NOTE_PIECE[msg.note]
            variant = TOM_NOTES.index(msg.note) if piece == "tom" else 0
            hits.append(Hit(t, piece, msg.velocity, -1, -1, variant))
    return hits


def load_truth(path: str | Path) -> Truth:
    path = Path(path)
    if path.suffix.lower() in (".mid", ".midi"):
        return Truth(_midi_hits(path), source=path)
    d = json.loads(path.read_text(encoding="utf-8"))
    raw = d if isinstance(d, list) else d["hits"]
    rel = lambda k: (path.parent / d[k]) if isinstance(d, dict) and d.get(k) else None
    return Truth([_hit(h) for h in raw], rel("audio"), rel("stem"), path)


def save_example(job_dir: Path, job: dict, hits: list[Hit], name: str | None = None, root: Path | None = None) -> Path:
    """Store a corrected hit list with its audio under the training folder; returns the truth.json path."""
    root = training_dir() if root is None else root
    stem_name = re.sub(r"[^\w.-]+", "_", Path(name or job.get("name") or "song").stem).strip("_") or "song"
    d = root / stem_name
    n = 2
    while d.exists() and n < 1000:
        d = root / f"{stem_name}_{n}"
        n += 1
    d.mkdir(parents=True)
    inputs = sorted(job_dir.glob("input.*"))
    audio = None
    if inputs:
        audio = "audio" + inputs[0].suffix
        shutil.copy2(inputs[0], d / audio)
    shutil.copy2(job_dir / "out" / "drums.wav", d / "drums.wav")
    doc = {"audio": audio, "stem": "drums.wav", "source_is_stem": bool(job.get("is_stem")), "name": job.get("name"),
           "hits": [{k: v for k, v in asdict(h).items()} for h in hits]}
    (d / "truth.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return d / "truth.json"
