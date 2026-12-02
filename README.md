# Drum Wizard

Song -> drum stem -> individual drum pieces -> MIDI / triggerable samples.

## Pipeline
1. **Drum isolation** (`stems.py`): Demucs `htdemucs` pulls the drum stem from a full mix.
2. **Piece detection** (`pieces.py`): onset detection, then each hit is classified as kick, snare, toms, closed/open hi-hat or cymbal.
3. **Export** (`export.py`): a General-MIDI drum `.mid` file (channel 10), plus one-shot WAV samples per piece.
4. **Live** (`live.py`): play the samples when your e-drum kit sends MIDI notes.

## Use
```
pip install -e '.[separation,live]'
drumwizard song.mp3 -o out          # full pipeline
drumwizard drums.wav --stem -o out  # skip Demucs if you already have a drum stem
drumwizard-ui                        # web UI (pip install -e '.[server]')
```

**Layered kit (optional).** The default export is one one-shot per piece in `out/samples/`. Add `--layers` (CLI) or press "Download layered kit" (UI) to also get `kit/kit.sfz` + `kit/samples/`: per MIDI note up to 3 velocity layers (soft / med / hard, the terciles of that note's hit velocities, merged when closer than 10 velocity steps) and up to 3 round-robin samples per layer. Only clean hits are used (nothing else on the attack, enough room before the next hit); a note with no clean hit still gets its best one. The `.sfz` maps them to the same notes as the `.mid` (ride keeps 51, split cymbals follow the UI mapping, toms by pitch slot), plays one-shot, and chokes an open hat when a closed hat plays. Layers with fewer samples repeat them so every layer cycles in step (`seq_length` / `seq_position`). Open it in any SFZ player (sfizz, Sforzando, ...).

**Tempo and quantize.** The tempo comes from librosa beat tracking on the drum audio. The `.mid` carries it as a tempo map (one tempo event per real change; wobble under 3 % is ignored, the lead-in before the first beat is tuned so the first beat lands on a whole beat), and every note keeps its real time through that map, so the file stays in sync with the audio and a DAW's grid follows the song. Quantizing is off by default: `--quantize 16|32` (1/16 or 1/32 notes) with `--strength 0-100` (default 100) in the CLI, or the "Quantize MIDI" controls in the UI. It only moves the MIDI notes; hit times, samples and the layered kit are never quantized. Two hits of the same note that snap onto the same grid line keep the louder one.

**Evaluate against your corrections.** After fixing a song's hits in the UI, press "Save as training example": the song, its drum stem and the corrected hit list are kept under `%LOCALAPPDATA%\DrumWizard\training\<song>\truth.json` (set `DRUMWIZARD_TRAINING` to move it; these are never expired like jobs). Then
```
drumwizard eval path\to\truth.json            # re-detect on the saved drum stem
drumwizard eval truth.json --full               # re-run Demucs on the original song too
drumwizard eval drums.mid --audio song.mp3      # a corrected .mid works as truth as well
```
prints precision, recall and F1 per piece and for onsets alone (a detected hit counts when its onset is within +-20 ms of a true one, `--tol-ms` to change), the macro F1, and which pieces were confused with which (e.g. `tom -> kick x12`). Hits are paired one-to-one, nearest first; `--json out.json` also writes the full confusion matrix.

**Play it from an e-drum kit.** `pip install -e '.[live]'`, then
```
drumwizard live --list                      # MIDI input ports
drumwizard live out\kit --port 1            # layered kit (kit.sfz from --layers or the UI zip)
drumwizard live out\samples --port 1        # or one sample per piece
```
One audio stream runs the whole time and mixes a pool of 32 voices (`--voices`), so hits ring out and overlap; when all are busy the oldest fades out in 2 ms. A layered kit plays its velocity layers and round-robin takes; a closed (42) or pedal (44) hi-hat chokes a ringing open hi-hat (46) with a 5 ms fade. Blocks are 64 frames (`--blocksize`). The audio API is picked for low latency: ASIO when available, else shared WASAPI on Windows (22 ms output latency measured on the dev PC; the default MME was ~90 ms and stalled with small blocks; `--api wdm-ks` gave 10 ms but stalled after a few blocks there). The kit is resampled to the device's own rate. Not yet tried with a real e-drum kit.

**Your own classifier (optional).** Once you have saved a few corrected songs, `drumwizard train` (all saved examples, or name truth files/folders; `-o classifier.joblib`) fits a small scikit-learn random forest on per-hit features (pitch and tonality, energy in 9 bands, spectral centroid / flatness / roll-off, zero crossings, decay, level). It is trained only on your corrected hit lists; no third-party weights. Onsets you deleted teach it to drop such onsets (once there are at least 5). It then labels hits instead of the rule-based `classify_hit` and instead of DrumSep: `drumwizard song.mp3 --classifier classifier.joblib`, or set `DRUMWIZARD_CLASSIFIER` to the file for the web UI (`/health` shows it). The >6 kHz hat/cymbal pass stays rule-based and is kept only if it helps on your songs.

`train` reports the model against the rules without testing on what it trained on: with 2+ songs each song is held out in turn and scored with the same eval as `drumwizard eval` (per-piece F1, rules -> model); with one song only a per-hit cross-validated accuracy. `drumwizard eval truth.json --classifier classifier.joblib` scores a model on any song. The model file is a pickle, so only load models you trained yourself. On synthetic test songs (a snare the "user" relabelled as tom, plus clicks they deleted) the held-out model reached macro F1 above 0.9 where the rules scored 0 on that tom; there are no real corrected songs yet, so there is no real-music figure.

## Web UI

`drumwizard-ui` serves http://127.0.0.1:8765 (this PC only). `--host 0.0.0.0` or a Tailscale address makes it reachable from other devices; `--port` changes the port.

Edits (add, move, reassign, delete) can be undone with the Undo / Redo buttons or Ctrl+Z / Ctrl+Shift+Z (also Ctrl+Y), up to 100 steps per opened job; quick repeated nudges of one hit count as one step. An undo simply sends the earlier hit list again, so the samples and the MIDI are re-cut from it and the slices come out as they were.

**Editing hits** (select a hit by clicking it; edits re-cut the samples and are used by the MIDI download):
- *Add*: double-click a lane on the timeline (or press "+ Hit at playhead"), choose the piece, "Add hit". It gets the average velocity of that piece.
- *Move*: drag a hit with the mouse (snaps to 5 ms), or Shift+Left/Right or the "5 ms" buttons (5 ms per step). The sample is re-cut from the new position.
- *Reassign / delete*: keys 1-9 / Del, or the "Change to" menu. Left/Right select the previous/next hit, Esc deselects.

**Jobs are kept on disk** under `%LOCALAPPDATA%\DrumWizard\jobs` (`~/.local/share/DrumWizard/jobs` elsewhere), so an uploaded song and its result survive a restart. A job that was still running when the server stopped is shown as failed; upload it again. Jobs older than 7 days are deleted when the server starts, on each new upload, and hourly. Settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `DRUMWIZARD_DATA` | see above | where jobs are stored |
| `DRUMWIZARD_KEEP_DAYS` | `7` | delete jobs older than this |
| `DRUMWIZARD_MAX_UPLOAD_MB` | `300` | largest accepted upload (bigger gets HTTP 413) |

Edits to a job's hits live in the browser until you download the MIDI file; reloading the page starts again from the detected hits.

**Start at Windows login** (Task Scheduler, no admin needed). From the project folder, after `pip install -e '.[server]'` in `.venv`:
```
powershell -ExecutionPolicy Bypass -File scripts\install-autostart.ps1                          # this PC only
powershell -ExecutionPolicy Bypass -File scripts\install-autostart.ps1 -HostName 100.70.135.52   # also over Tailscale (use your own address)
Start-ScheduledTask -TaskName DrumWizardUI                                                       # start now, without logging out
```
The server runs hidden as task `DrumWizardUI` under `drumwizard.supervisor`. It restarts the server 30 s after it stops (e.g. the Tailscale address was not up yet). If it restarts more than 5 times in 10 minutes it writes a `CRASH LOOP` line to the log and waits 10 minutes (then 20, up to 1 hour) before trying again. The log is `%LOCALAPPDATA%\DrumWizard\server.log`, rotated at about 5 MB with 3 files kept (`server.log`, `.1`, `.2`); set `DRUMWIZARD_LOG` to move it. The default host stays `127.0.0.1`; only pass another one if you want other devices to reach it. Remove with `scripts\uninstall-autostart.ps1` (also stops the running server). If you move the project folder, run the install script again.

`GET /health` returns `{status, version, uptime_s, jobs: {total, done, error, ...}, drumsep, cuda, gpu}` for a quick check, e.g. `curl http://127.0.0.1:8765/health`.

## Performance (GPU)

Demucs uses CUDA when torch sees a GPU; otherwise it falls back to the CPU and prints/logs a warning saying why (a CPU-only torch build, or no usable driver). Each run prints `[drumwizard] Demucs {...}` with the device, separation seconds and peak VRAM.

Measured on the dev PC (RTX 3060 12 GB, torch 2.14 + CUDA 12.6), one 3 min 33 s song (213 s of audio), `htdemucs`, DrumSep off:

| | Demucs separation | Whole pipeline (incl. model load, MP3 decode, hit detection, samples) | Peak VRAM (torch allocated) |
|---|---|---|---|
| first run | 17.4 s (about 12x real time) | 50 s | 549 MB |
| warm run | 12.6 s (about 17x real time) | 25 s | 549 MB |

CPU timing was not measured.

**Deterministic.** The same file gives the same drum stem and the same hits every time. The earlier 1410 vs 1406 difference came from Demucs' `shifts` averaging, which draws a random time shift from Python's `random` (measured on a 30 s clip: 230 / 229 / 234 hits unseeded, 237 / 237 / 237 and bit-identical stems seeded). `stems.deterministic()` seeds `random` and torch and forces deterministic cuDNN kernels around Demucs and DrumSep, then restores the caller's state. The KMeans steps (cymbal and tom splits) already use `random_state=0`. Results can still differ between different GPUs or torch versions.

## Tests

`pytest -q` runs everything. Tests marked `slow` (real Demucs / DrumSep models, downloads) are skipped unless you run `pytest -m slow`; CI runs `pytest -q -m "not slow"` (see `.github/workflows/ci.yml`).

## Status / next steps
- Done: pipeline skeleton, MIDI export, sample slicing, synthetic-audio test.
- Piece classification is a rule-based baseline; thresholds need tuning on real recordings.
  The next upgrade is a learned model (e.g. a DrumSep-style per-piece separator) behind `classify_hit`.
- Done: local web UI (`drumwizard-ui`, then open http://127.0.0.1:8765): upload, hit timeline with playback, select a hit to reassign it to another piece or delete it (keys 1-9, Del), add a missed hit, move a hit in 5 ms steps, audition samples, per-piece MIDI note map, MIDI download, and live kit triggering through browser Web MIDI (Chrome/Edge).
- Cymbals: stay one "Cymbal / crash" piece by default. If 2-3 clearly different cymbals are detected (by brightness and decay), the UI offers a "Split cymbals" toggle giving each its own lane, sample and MIDI note (49, 57, 51). 51 is also the ride's note, so when a ride exists (DrumSep finds one) the split cymbals are crashes only: 49, 57 and 52 (china; 55 is the next free crash note).
- Not built yet: a packaged desktop shell (Tauri/Electron). `drumwizard live` (mixer unit-tested, audio output checked on the dev PC) and Web MIDI are untested with a real e-drum kit.
