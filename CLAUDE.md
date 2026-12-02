# Drum Wizard: project context

Goal: a local desktop-style app (like "QT Stems") that takes a song, isolates the drum stem, splits that into
individual drum pieces, and maps each to MIDI so it can drive an e-drum kit. Output is both a `.mid` file
(General MIDI drum notes, channel 10) and one-shot samples triggerable from a MIDI kit. Eventually may be sold,
so keep the licensing and copyright notes in README in mind (not legal advice; check Demucs weights and any
future model licenses).

## Layout
- `drumwizard/stems.py`: Demucs `htdemucs` drum isolation (needs `[separation]` extra). Runs on CUDA when available, else CPU with a warning; `LAST_STATS` holds the last run's seconds and peak VRAM (timings in README).
- `drumwizard/pieces.py`: onset detection + rule-based hit classification (`classify_hit`, the seam to swap for a learned model); `assign_cymbal_variants` clusters cymbal hits into 1-3 distinct cymbals. Toms are one `tom` piece; `assign_tom_variants` clusters them by pitch (f0) into up to 6 GM tom slots (`variant` = slot in `gm.TOM_NOTES`), each with its own lane, note and sample. Kick vs tom is decided by f0 (<68 Hz = kick).
- `drumwizard/export.py`: MIDI writer (`note_for` resolves per-cymbal notes) and per-piece one-shot sample slicing.
- `drumwizard/pipeline.py`: `run_pipeline()` used by both CLI and server.
- `drumwizard/edit.py`: validates a hit list edited in the UI (`clean_hits`) and re-slices moved/new hits (`reslice`); `drumwizard/jobs.py`: on-disk job storage (`job.json` per job folder), reload after restart, 7-day cleanup, upload cap (env vars in README).
- `drumwizard/server.py` + `static/index.html`: FastAPI backend and single-page vanilla-JS UI (`drumwizard-ui` -> http://127.0.0.1:8765).
- `drumwizard/evaluate.py` + `truth.py`: `drumwizard eval` (P/R/F1 per piece, +-20 ms, confusions); truth.json saved from the UI under the training dir.
- `drumwizard/learn.py`: optional RandomForest hit classifier (`drumwizard train`, `--classifier`, env DRUMWIZARD_CLASSIFIER) replacing classify_hit/DrumSep; detect_hits(y, sr, classifier).
- `drumwizard/live.py`: `drumwizard live`; one OutputStream + voice-pool `Mixer` (32 voices, chokes, velocity layers / round-robin from kit.sfz). Mixer unit-tested; audio output checked on the dev PC (WASAPI 22 ms); **untested with a real e-drum kit**. The UI also does kit triggering via browser Web MIDI (Chrome/Edge).
- `tests/`: synthetic-audio tests (pytest). Run `pytest -q` (tests marked `slow` use the real Demucs/DrumSep models and are skipped by default; `pytest -m slow` runs them).

## Setup on a new machine
```
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e '.[server,separation,live,dev]'
# NVIDIA GPU: install CUDA PyTorch from pytorch.org first for much faster Demucs
pytest -q
drumwizard-ui
```

## Done
Undo/redo of hit edits in the UI (client snapshots, 100 steps), `/health`, supervised autostart with log rotation, layered SFZ kit export, MIDI tempo map + optional quantize, first real-song GPU run (Demucs ~12-17x real time on the RTX 3060). Pipeline, MIDI export, samples, web UI (timeline, playback, audition, per-piece MIDI note map, MIDI download,
Web MIDI kit triggering), hit select/reassign/delete (keys 1-9, Del, arrows), add hit (double-click) and move hit (drag / Shift+arrows, 5 ms), cymbal split toggle (collapsed by default; crashes only when a ride exists, ride keeps note 51), persistent jobs, Windows login autostart (`scripts/`), CI (`.github/workflows/ci.yml`).

## Known problems / next steps (highest value first)
1. **Test on real songs/drum stems.** Everything so far was tuned on synthetic audio. Classifier thresholds are guesses.
2. Cymbal tail suppression (`_suppress_cymbal_tails`) and a >6 kHz hat/cymbal layer (`_add_top_layer`) are in but only count-checked on the Dragon stem (kick 2028, snare 516, tom_high 463, cymbal 694, hats 653); nobody has listened to the result yet. Kick count (2179) still looks high; tom pitch rules (`TOM_F0`, `TOM_MAX_HI`) are guesses from histograms, unverified by ear; toms stacked with a kick are labelled kick.
3. Pieces are not truly separated: overlapping sounds (cymbal ringing over a kick) confuse classification and samples carry bleed. A learned per-piece model (DrumSep-style) behind `classify_hit` is the real fix; check its license for commercial use.
4. Package as a desktop app (Tauri/Electron + bundled Python) once quality is acceptable.
5. Test `live.py` / Web MIDI with a real e-drum kit.

## Conventions
Match the existing terse style. Prefer small, tested changes; run `pytest -q` before committing. Don't add dependencies
casually: a package name that comes only from an error message should be verified before installing.
