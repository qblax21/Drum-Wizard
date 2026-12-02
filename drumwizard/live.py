"""Live use: play the kit's samples when an e-drum kit sends MIDI notes.

One audio output stream runs for the whole session; its callback asks a `Mixer` for each small block. The mixer
holds a pool of voices (32 by default), so hits ring out and overlap instead of cutting each other off. When the
pool is full the oldest voice is reused. A layered kit (`kit.sfz` from `drumwizard --layers` or the UI's
"Download layered kit") gives velocity layers and round-robin; a plain samples folder gives one sample per piece.
A closed hi-hat (42) or pedal hi-hat (44) chokes a ringing open hi-hat (46) with a short fade, like a real hat.

MIDI arrives on rtmidi's thread; it only appends to a queue the audio callback drains, so the two never share
voice state. Nothing here needs audio hardware except `run`, so the mixer logic is unit-tested directly.
"""
import re
import threading
from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf

from .gm import GM_NOTES

VOICES = 32
BLOCKSIZE = 64            # frames per callback: ~1.5 ms at 44.1 kHz
CHOKE_FADE = 0.005        # s: fade-out of a choked voice (no click)
STEAL_FADE = 0.002        # s: fade-out of a voice reused because the pool is full
MAX_FADING = 8            # fading voices allowed on top of the pool
OPEN_HAT, CLOSED_HAT, PEDAL_HAT = 46, 42, 44
CHOKES = {OPEN_HAT: {CLOSED_HAT, PEDAL_HAT}}   # ringing note -> notes that silence it
KIT_VELTRACK = 0.6        # layered kit: the layers carry most of the dynamics (matches amp_veltrack=60 in the .sfz)
SINGLE_VELTRACK = 1.0     # one sample per piece: velocity sets the whole level


def vel_gain(vel: int, track: float) -> float:
    """SFZ-style amp_veltrack: track=1 -> (vel/127)^2, track=0 -> always 1."""
    v = max(0, min(127, vel)) / 127
    return (1 - track) + track * v * v


class Kit:
    """note -> velocity layers -> round-robin samples, all mono float32 at one sample rate."""

    def __init__(self, sr: int, veltrack: float = KIT_VELTRACK):
        self.sr, self.veltrack = sr, veltrack
        self.layers: dict[int, list[tuple[int, int, list[np.ndarray]]]] = {}   # note -> [(lovel, hivel, [rr samples])]
        self.chokes: dict[int, set[int]] = {k: set(v) for k, v in CHOKES.items()}
        self._rr: dict[int, int] = {}

    def add(self, note: int, data: np.ndarray, lovel: int = 1, hivel: int = 127, rr: int = 1) -> None:
        """Add a sample as round-robin take `rr` (1-based) of the layer lovel..hivel."""
        layers = self.layers.setdefault(note, [])
        for lo, hi, takes in layers:
            if (lo, hi) == (lovel, hivel):
                break
        else:
            takes = []
            layers.append((lovel, hivel, takes))
            layers.sort(key=lambda x: x[0])
        while len(takes) < rr:
            takes.append(None)
        takes[rr - 1] = np.asarray(data, dtype=np.float32)

    def resample(self, sr: int) -> None:
        """Convert every sample to `sr` (the output device's rate)."""
        if sr == self.sr:
            return
        import librosa
        for layers in self.layers.values():
            for _, _, takes in layers:
                takes[:] = [None if t is None else librosa.resample(t, orig_sr=self.sr, target_sr=sr).astype(np.float32)
                            for t in takes]
        self.sr = sr

    def pick(self, note: int, vel: int) -> np.ndarray | None:
        """The sample to play: the layer whose velocity range holds `vel` (nearest one otherwise), next round-robin take."""
        layers = self.layers.get(note)
        if not layers:
            return None
        layer = next((l for l in layers if l[0] <= vel <= l[1]), None)
        if layer is None:
            layer = min(layers, key=lambda l: min(abs(vel - l[0]), abs(vel - l[1])))
        takes = [t for t in layer[2] if t is not None]
        if not takes:
            return None
        i = self._rr.get(note, 0)
        self._rr[note] = i + 1   # one counter per note, so every layer cycles in step (like seq_position)
        return takes[i % len(takes)]


def _read(path: Path, sr: int | None) -> tuple[np.ndarray, int]:
    y, s = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr and s != sr:
        import librosa
        y, s = librosa.resample(y, orig_sr=s, target_sr=sr).astype(np.float32), sr
    return y, s


def load_sfz(path: str | Path) -> Kit:
    """Read a kit.sfz as Drum Wizard writes it (<group> key= group= off_by=, <region> sample= lovel= hivel= seq_position=)."""
    path = Path(path)
    kit, note, groups, off_by = None, None, {}, {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("//")[0].strip()
        if not line:
            continue
        kv = dict(re.findall(r"(\w+)=(\S+)", line))
        if line.startswith("<group>"):
            note = int(kv["key"]) if "key" in kv else None
            if note is not None and "group" in kv:
                groups[note] = int(kv["group"])
                if "off_by" in kv:
                    off_by[note] = int(kv["off_by"])
        elif line.startswith("<region>") and note is not None and "sample" in kv:
            y, sr = _read(path.parent / kv["sample"], kit.sr if kit else None)
            kit = kit or Kit(sr, KIT_VELTRACK)
            kit.add(note, y, int(kv.get("lovel", 1)), int(kv.get("hivel", 127)), int(kv.get("seq_position", 1)))
    if kit is None:
        raise ValueError(f"no samples found in {path}")
    # SFZ chokes: a note in group g is silenced by any note whose group is its off_by
    for n, off in off_by.items():
        kit.chokes.setdefault(n, set()).update(m for m, g in groups.items() if g == off)
    return kit


def load_samples(folder: str | Path, notes: dict | None = None) -> Kit:
    """One sample per piece from a samples folder (kick.wav, snare.wav, ...), mapped to the GM notes."""
    notes = notes or GM_NOTES
    kit = None
    for p in sorted(Path(folder).glob("*.wav")):
        key = p.stem
        if key not in notes:
            continue
        y, sr = _read(p, kit.sr if kit else None)
        kit = kit or Kit(sr, SINGLE_VELTRACK)
        kit.add(int(notes[key]), y)
    if kit is None:
        raise ValueError(f"no piece samples (kick.wav, snare.wav, ...) in {folder}")
    return kit


def load_kit(path: str | Path) -> Kit:
    p = Path(path)
    if p.is_dir() and (p / "kit.sfz").exists():
        p = p / "kit.sfz"
    return load_sfz(p) if p.suffix.lower() == ".sfz" else load_samples(p)


class Voice:
    __slots__ = ("note", "data", "pos", "gain", "fade", "fade_step", "age")

    def __init__(self, note, data, gain, age):
        self.note, self.data, self.pos, self.gain, self.age = note, data, 0, gain, age
        self.fade, self.fade_step = 1.0, 0.0   # fade level and its per-sample decrement (0 = not fading)

    def release(self, samples: int) -> None:
        if self.fade_step == 0.0:
            self.fade_step = self.fade / max(1, samples)


class Mixer:
    """Voice pool + mixing. `trigger` may be called from any thread; `render` runs in the audio callback."""

    def __init__(self, kit: Kit, voices: int = VOICES, master: float = 0.8):
        if voices < 1:
            raise ValueError("need at least one voice")
        self.kit, self.max_voices, self.master = kit, voices, master
        self.voices: list[Voice] = []
        self.pending: deque = deque()
        self._age = 0
        self.lock = threading.Lock()   # only guards against two render() calls; triggers go through the deque

    def trigger(self, note: int, vel: int) -> None:
        if vel > 0:
            self.pending.append((note, vel))

    def _start(self, note: int, vel: int) -> None:
        sr = self.kit.sr
        for v in self.voices:   # chokes first: a closed/pedal hat silences a ringing open hat
            if note in self.kit.chokes.get(v.note, ()):
                v.release(int(CHOKE_FADE * sr))
        data = self.kit.pick(note, vel)
        if data is None or not len(data):
            return
        live = [v for v in self.voices if v.fade_step == 0.0]
        if len(live) >= self.max_voices:   # pool full: the oldest sounding voice fades out in 2 ms to make room
            min(live, key=lambda v: v.age).release(int(STEAL_FADE * sr))
        while len(self.voices) >= self.max_voices + MAX_FADING:   # too many fades at once: drop the oldest outright
            self.voices.remove(min(self.voices, key=lambda v: (v.fade_step == 0.0, v.age)))
        self._age += 1
        self.voices.append(Voice(note, data, self.master * vel_gain(vel, self.kit.veltrack), self._age))

    def render(self, frames: int) -> np.ndarray:
        with self.lock:
            while self.pending:
                self._start(*self.pending.popleft())
            out = np.zeros(frames, dtype=np.float32)
            keep = []
            for v in self.voices:
                n = min(frames, len(v.data) - v.pos)
                if v.fade_step:
                    n = min(n, int(np.ceil(v.fade / v.fade_step)))
                    env = v.fade - v.fade_step * np.arange(1, n + 1, dtype=np.float32)
                    out[:n] += v.data[v.pos:v.pos + n] * (v.gain * np.maximum(env, 0))
                    v.fade -= v.fade_step * n
                else:
                    out[:n] += v.data[v.pos:v.pos + n] * v.gain
                v.pos += n
                if v.pos < len(v.data) and v.fade > 1e-6:
                    keep.append(v)
            self.voices = keep
            np.tanh(out, out=out)   # soft limit: loud overlapping hits saturate instead of wrapping
            return out


# Host APIs tried in order when none is given. Measured on the dev PC (Windows, 64-frame blocks): the default MME
# adds ~90 ms and gave no callbacks at all; shared WASAPI ran steadily at 22 ms; WDM-KS opened at 10 ms but stalled
# after a few blocks, so it is only used when asked for (--api wdm-ks). ASIO (a driver's own, lowest) comes first
# when PortAudio was built with it.
API_ORDER = ["ASIO", "Windows WASAPI", "Core Audio", "JACK Audio Connection Kit", "ALSA"]
OPT_IN_APIS = ["Windows WDM-KS", "Windows DirectSound", "MME"]


def output_candidates(sd, api: str | None = None, device=None) -> list[tuple[int, int, str]]:
    """[(device index, sample rate, host API name)] to try, best first. `device` (index or name part) wins over `api`."""
    apis = sd.query_hostapis()
    if device is not None:
        d = sd.query_devices(device, "output")
        idx = d["index"] if "index" in d else device
        return [(idx, int(d["default_samplerate"]), apis[d["hostapi"]]["name"])]
    order = [a for a in API_ORDER + ([] if api is None else OPT_IN_APIS) if api is None or api.lower() in a.lower()]
    if api and not order:
        order = [a["name"] for a in apis if api.lower() in a["name"].lower()]
    out = []
    for name in order:
        for a in apis:
            if a["name"] == name and a.get("default_output_device", -1) >= 0:
                d = sd.query_devices(a["default_output_device"])
                out.append((a["default_output_device"], int(d["default_samplerate"]), name))
    if api is None:
        d = sd.query_devices(kind="output")
        out.append((None, int(d["default_samplerate"]), "default"))
    return out


def list_ports() -> list[str]:
    import rtmidi
    return rtmidi.MidiIn().get_ports()


def handle_midi(mixer: Mixer, message) -> None:
    """Feed one raw MIDI message (status, note, velocity) to the mixer: note-ons on any channel trigger."""
    if len(message) >= 3 and message[0] & 0xF0 == 0x90 and message[2] > 0:
        mixer.trigger(message[1], message[2])


def open_output(sd, kit: Kit, mixer: "Mixer", blocksize: int, api: str | None = None, device=None):
    """Open the first output that works, at the device's own rate (shared-mode WASAPI rejects any other); the kit is
    resampled to it. Returns (started stream, host API name)."""
    def audio(outdata, frames, _time, status):
        outdata[:] = mixer.render(frames)[:, None]

    errors = []
    for dev, sr, name in output_candidates(sd, api, device):
        try:
            if sr != kit.sr:
                kit.resample(sr)
            stream = sd.OutputStream(samplerate=sr, blocksize=blocksize, channels=1, dtype="float32", latency="low",
                                     callback=audio, device=dev)
            stream.start()
            return stream, name
        except Exception as e:   # PortAudio errors differ per API; try the next one
            errors.append(f"{name}: {e}")
    raise RuntimeError("could not open an audio output: " + "; ".join(errors))


def run(kit_path: str | Path, port: int = 0, voices: int = VOICES, blocksize: int = BLOCKSIZE, device=None,
        api: str | None = None) -> None:
    """Play `kit_path` (kit.sfz, a kit folder, or a samples folder) from MIDI input `port`. Blocks until Ctrl-C."""
    import time

    import rtmidi
    import sounddevice as sd

    kit = load_kit(kit_path)
    mixer = Mixer(kit, voices)
    stream, name = open_output(sd, kit, mixer, blocksize, api, device)
    mi = rtmidi.MidiIn()
    mi.open_port(port)
    mi.set_callback(lambda event, _: handle_midi(mixer, event[0]))
    print(f"Listening on {mi.get_port_name(port)}: {len(kit.layers)} notes, {voices} voices. Audio: {name}, "
          f"{kit.sr} Hz, {blocksize} frames/block, output latency {stream.latency * 1000:.1f} ms. Ctrl-C to stop")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        stream.close()
        mi.close_port()
