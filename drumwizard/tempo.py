"""Tempo detection (librosa beat tracking), a MIDI tempo map built from it, and optional grid quantizing.

Quantizing only moves MIDI note times. Hits keep their detected times and the samples are never touched.
"""
from dataclasses import dataclass, field

import librosa
import numpy as np
from scipy.ndimage import median_filter

TPB = 480                  # MIDI ticks per quarter note
CHANGE = 0.03              # a new tempo event only when the local tempo moved by more than 3 %
SMOOTH_BEATS = 17          # median filter over this many beats before looking for tempo changes
MIN_BPM, MAX_BPM = 30.0, 300.0
GRIDS = (16, 32)           # 1/16 and 1/32 notes


@dataclass
class TempoMap:
    """Piecewise-constant tempo: segments = [(start seconds, bpm)], the first starting at 0.

    `anchor` = ticks (mod one beat) where the first detected beat falls; 0 when the map was built so beats sit on
    whole beats (the usual case), so a DAW's beat grid lines up with the detected beats."""
    segments: list = field(default_factory=lambda: [(0.0, 120.0)])
    anchor: int = 0

    @classmethod
    def constant(cls, bpm: float) -> "TempoMap":
        return cls([(0.0, float(bpm))], 0)

    def ticks(self, t: float) -> float:
        """MIDI tick of `t` seconds (fractional)."""
        tick = 0.0
        for i, (start, bpm) in enumerate(self.segments):
            end = self.segments[i + 1][0] if i + 1 < len(self.segments) else float("inf")
            if t < end:
                return tick + (t - start) * bpm / 60 * TPB
            tick += (end - start) * bpm / 60 * TPB
        return tick

    def to_dict(self) -> dict:
        return {"segments": [[round(t, 4), round(b, 3)] for t, b in self.segments], "anchor": self.anchor}

    @classmethod
    def from_dict(cls, d: dict) -> "TempoMap":
        return cls([(float(t), float(b)) for t, b in d["segments"]], int(d.get("anchor", 0)))


def build_map(beats: np.ndarray, bpm: float) -> TempoMap:
    """Tempo map from beat times: starts at the first beat, follows slow drift, ignores small wobble."""
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 4:
        return TempoMap.constant(bpm)
    local = 60.0 / np.clip(np.diff(beats), 60.0 / MAX_BPM, 60.0 / MIN_BPM)
    local = median_filter(local, size=min(SMOOTH_BEATS, len(local)), mode="nearest")
    segs = [(float(beats[0]), float(local[0]))]
    for t, b in zip(beats[1:-1], local[1:]):
        if abs(b - segs[-1][1]) / segs[-1][1] > CHANGE:
            segs.append((float(t), float(b)))
    b0 = segs[0][0]
    if b0 < 0.01:
        return TempoMap([(0.0, segs[0][1])] + segs[1:], 0)
    # lead-in before the first beat: pick its tempo so the first beat lands exactly on a whole beat
    n = max(1, round(b0 * segs[0][1] / 60))
    pre = n * 60.0 / b0
    if MIN_BPM <= pre <= MAX_BPM:
        return TempoMap([(0.0, pre)] + segs, 0)
    m = TempoMap([(0.0, segs[0][1])] + segs[1:], 0)
    m.anchor = int(round(m.ticks(b0))) % TPB
    return m


def detect_tempo(y: np.ndarray, sr: int) -> tuple[float, TempoMap]:
    """(overall bpm, tempo map) from librosa beat tracking on the drum audio. 120 bpm / constant if nothing is found."""
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    bpm = float(np.atleast_1d(tempo)[0])
    if not bpm > 0:
        return 120.0, TempoMap.constant(120.0)
    return bpm, build_map(beats, bpm)


@dataclass
class Quantize:
    grid: int = 16          # 16 = 1/16 notes, 32 = 1/32 notes
    strength: float = 100.0  # 0 = leave alone ... 100 = exactly on the grid

    def __post_init__(self):
        if self.grid not in GRIDS:
            raise ValueError(f"grid must be one of {GRIDS}")
        self.strength = float(np.clip(self.strength, 0, 100))

    def apply(self, tick: float, anchor: int = 0) -> int:
        g = TPB * 4 / self.grid
        snapped = round((tick - anchor) / g) * g + anchor
        return int(round(tick + (snapped - tick) * self.strength / 100))
