"""Multi-sample kit export: up to 3 velocity layers per MIDI note (soft / med / hard), each with up to 3
round-robin samples, plus an .sfz file that maps them to the same notes the MIDI export uses.

The default export (`export.write_samples`, one sample per piece) is unchanged; this is the opt-in richer one.
Only clean hits become samples: nothing else playing on the attack and enough undisturbed room before the next
hit. Layers are the terciles of the clean hits' velocities, merged when too close to be a real difference.
"""
from pathlib import Path

import numpy as np
import soundfile as sf

from .export import SAMPLE_WANT, _quality, finish_sample, note_for, slice_cutter
from .gm import GM_NOTES, crash_only
from .pieces import Hit

MAX_LAYERS = 3
MAX_ROUND_ROBIN = 3
MIN_VEL_GAP = 10          # layers whose median velocities are closer than this are one layer
MIN_ROOM = 0.5            # a clean hit has at least this fraction of SAMPLE_WANT undisturbed
LAYER_NAMES = {1: ["all"], 2: ["soft", "hard"], 3: ["soft", "med", "hard"]}
CHOKE = {"hihat_closed": (1, None), "hihat_open": (2, 1)}   # piece -> (group, off_by): a closed hat cuts the open one


def _label(h: Hit, notes: dict) -> str:
    if h.piece == "tom" or (h.piece == "cymbal" and f"cymbal_{h.variant}" in notes):
        return f"{h.piece}_{h.variant}"
    return h.piece


def _layers(vels: list[int]) -> list[list[int]]:
    """Positions (into `vels`, any order) grouped into velocity layers, soft to hard."""
    order = sorted(range(len(vels)), key=lambda i: vels[i])
    if len(order) < 2:
        return [order]
    groups = [list(g) for g in np.array_split(np.array(order), min(MAX_LAYERS, len(order))) if len(g)]
    merged = [groups[0]]
    for g in groups[1:]:
        if np.median([vels[i] for i in g]) - np.median([vels[i] for i in merged[-1]]) < MIN_VEL_GAP:
            merged[-1] = merged[-1] + g
        else:
            merged.append(g)
    return merged


def plan_layers(hits: list[Hit], room: list[tuple[bool, int]], quality, sr: int) -> list[dict]:
    """For the hits of one MIDI note: [{name, lovel, hivel, hits: [hit index ...]}] soft to hard (hits = round-robin picks)."""
    idx = list(range(len(hits)))
    p = hits[0].piece
    want = SAMPLE_WANT.get(p, 0.3) * sr

    def clean(i):
        return not room[i][0] and room[i][1] >= MIN_ROOM * want

    pool = [i for i in idx if clean(i)] or [max(idx, key=lambda i: (not room[i][0], room[i][1], hits[i].velocity))]
    groups = _layers([hits[i].velocity for i in pool])
    names = LAYER_NAMES[len(groups)]
    out = []
    for name, g in zip(names, groups):
        members = [pool[j] for j in g]
        ranked = sorted(members, key=lambda i: (min(room[i][1], want), quality(i)), reverse=True)
        out.append({"name": name, "members": members, "hits": ranked[:MAX_ROUND_ROBIN]})
    # velocity ranges: split halfway between neighbouring layers' hits, no gaps or overlaps over 1..127
    lo = 1
    for k, layer in enumerate(out):
        if k + 1 < len(out):
            hi = (max(hits[i].velocity for i in layer["members"]) + min(hits[i].velocity for i in out[k + 1]["members"])) // 2
            hi = min(max(hi, lo), 126)
        else:
            hi = 127
        layer["lovel"], layer["hivel"] = lo, hi
        lo = hi + 1
    return out


def write_kit(y: np.ndarray, sr: int, hits: list[Hit], out_dir: str | Path, sources: dict[str, np.ndarray] | None = None,
              notes: dict | None = None, name: str = "Drum Wizard kit") -> dict:
    """Write `<out_dir>/kit.sfz` and `<out_dir>/samples/<label>_<layer>_<n>.wav`. Returns {note: [region dicts]}.

    Each MIDI note (as the MIDI export would assign it from `notes`) gets its own layers, so the .sfz plays the same
    notes the .mid file contains. A note whose hits are all unclean still gets its best single hit."""
    notes = notes or GM_NOTES
    if any(h.piece == "ride" for h in hits):
        notes = crash_only(notes)
    out_dir = Path(out_dir)
    samples = out_dir / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    room, slice_of = slice_cutter(y, sr, hits, sources)

    by_note: dict[int, list[int]] = {}
    for i, h in enumerate(hits):
        by_note.setdefault(note_for(h, notes), []).append(i)

    regions: dict[int, list[dict]] = {}
    labels: dict[int, str] = {}
    for note in sorted(by_note):
        ids = by_note[note]
        sub = [hits[i] for i in ids]
        layers = plan_layers(sub, [room[i] for i in ids], lambda j: _quality(slice_of(ids[j]), sub[j].piece, sr)
                             if sub[j].piece in ("hihat_closed", "tom") else 0.0, sr)
        labels[note] = label = _label(sub[0], notes)
        rr = max(len(layer["hits"]) for layer in layers)   # one sequence length per note so every layer cycles in step
        regions[note] = []
        for layer in layers:
            picks = layer["hits"]
            for pos in range(rr):
                j = picks[pos % len(picks)]   # a layer with fewer takes repeats them
                fn = f"{label}_{layer['name']}_{pos % len(picks) + 1}.wav"
                if not (samples / fn).exists():
                    h = sub[j]
                    sf.write(str(samples / fn), finish_sample(slice_of(ids[j]), h.piece, sr), sr)
                regions[note].append({"sample": f"samples/{fn}", "lovel": layer["lovel"], "hivel": layer["hivel"],
                                      "seq_length": rr, "seq_position": pos + 1, "layer": layer["name"],
                                      "piece": sub[j].piece})
    (out_dir / "kit.sfz").write_text(_sfz(regions, labels, name), encoding="utf-8")
    return regions


def _sfz(regions: dict[int, list[dict]], labels: dict[int, str], name: str) -> str:
    lines = [f"// {name}", "// Made by Drum Wizard. Each note: velocity layers (soft/med/hard) x round-robin samples.", "",
             "<control>"]
    lines += [f"label_key{n}={labels[n]}" for n in regions]
    lines += ["", "<global>", "loop_mode=one_shot", "amp_veltrack=60", "ampeg_release=0.05", ""]
    for note, regs in regions.items():
        piece = regs[0]["piece"]
        grp = ""
        if piece in CHOKE:
            g, off = CHOKE[piece]
            grp = f" group={g}" + (f" off_by={off} off_mode=fast" if off else "")
        lines.append(f"<group> key={note}{grp}")
        for r in regs:
            seq = f" seq_length={r['seq_length']} seq_position={r['seq_position']}" if r["seq_length"] > 1 else ""
            lines.append(f"<region> sample={r['sample']} lovel={r['lovel']} hivel={r['hivel']}{seq}")
        lines.append("")
    return "\n".join(lines)
