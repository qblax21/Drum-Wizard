import argparse
from pathlib import Path

from .export import write_midi
from .tempo import GRIDS, Quantize, TempoMap


from .pipeline import run_pipeline


def eval_main(argv):
    import json
    import tempfile
    from .evaluate import TOL, evaluate, format_report
    from .pieces import Hit
    from .truth import load_truth
    ap = argparse.ArgumentParser(prog="drumwizard eval", description="Re-run detection on a song and score it against your corrected hits.")
    ap.add_argument("truth", help="corrected hits: a truth.json saved from the UI (or a hit-list JSON, or a .mid)")
    ap.add_argument("--audio", help="song or drum stem to run on (default: the audio saved next to the truth file)")
    ap.add_argument("--stem", action="store_true", help="--audio is already an isolated drum stem")
    ap.add_argument("--full", action="store_true", help="run Demucs on the original song instead of the saved drum stem")
    ap.add_argument("--drumsep", action="store_true", help="detect with DrumSep (needs the drumsep extra)")
    ap.add_argument("--tol-ms", type=float, default=TOL * 1000, help="onset tolerance in ms (default 20)")
    ap.add_argument("--json", help="also write the full result (incl. confusion matrix) to this file")
    ap.add_argument("--classifier", help="score a trained model (drumwizard train) instead of the rules")
    a = ap.parse_args(argv)
    t = load_truth(a.truth)
    src, is_stem = (Path(a.audio), a.stem) if a.audio else t.audio_for(a.full)
    with tempfile.TemporaryDirectory(prefix="drumwizard-eval-") as d:
        res = run_pipeline(src, d, is_stem, a.drumsep, a.classifier or False)
    pred = [Hit(**h) for h in res["hits"]]
    r = evaluate(t.hits, pred, a.tol_ms / 1000)
    print(format_report(r, f"{Path(a.truth).name} on {src.name}"))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1), encoding="utf-8")
    return r


def live_main(argv):
    from . import live
    ap = argparse.ArgumentParser(prog="drumwizard live", description="Play the kit from an e-drum kit's MIDI (needs the live extra).")
    ap.add_argument("kit", nargs="?", help="kit.sfz (or its folder) from --layers, or a samples folder")
    ap.add_argument("--list", action="store_true", help="list MIDI input ports and exit")
    ap.add_argument("--port", type=int, default=0, help="MIDI input port number (see --list)")
    ap.add_argument("--voices", type=int, default=live.VOICES, help=f"voices that can sound at once (default {live.VOICES})")
    ap.add_argument("--blocksize", type=int, default=live.BLOCKSIZE, help=f"audio frames per block (default {live.BLOCKSIZE})")
    ap.add_argument("--device", help="audio output device (name or number, see python -m sounddevice)")
    ap.add_argument("--api", help="audio host API, e.g. wasapi, wdm-ks, asio (default: lowest-latency one that opens)")
    a = ap.parse_args(argv)
    if a.list or not a.kit:
        for i, name in enumerate(live.list_ports()):
            print(f"{i}: {name}")
        return
    dev = int(a.device) if a.device and a.device.isdigit() else a.device
    live.run(a.kit, a.port, a.voices, a.blocksize, dev, a.api)


def train_main(argv):
    from .learn import format_train_report, train
    from .truth import load_truth, training_dir
    ap = argparse.ArgumentParser(prog="drumwizard train", description="Train the in-house hit classifier on your corrected hits.")
    ap.add_argument("truth", nargs="*", help="truth.json files or folders holding them (default: every saved training example)")
    ap.add_argument("-o", "--out", default="classifier.joblib", help="model file to write (default classifier.joblib)")
    ap.add_argument("--full", action="store_true", help="run Demucs on the original songs instead of the saved drum stems")
    a = ap.parse_args(argv)
    paths = []
    for p in (a.truth or [training_dir()]):
        p = Path(p)
        paths += sorted(p.rglob("truth.json")) if p.is_dir() else [p]
    if not paths:
        raise SystemExit(f"no truth.json found (save corrected songs with the UI's 'Save as training example' first)")
    model, rep = train([load_truth(p) for p in paths], a.full)
    model.save(a.out)
    print(format_train_report(rep))
    print(f"Model: {a.out}  (use it with --classifier {a.out}, or set DRUMWIZARD_CLASSIFIER for the web UI)")
    return rep


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "eval":
        return eval_main(argv[1:])
    if argv and argv[0] == "train":
        return train_main(argv[1:])
    if argv and argv[0] == "live":
        return live_main(argv[1:])
    ap = argparse.ArgumentParser(prog="drumwizard")
    ap.add_argument("input", help="song file (or a drum stem with --stem)")
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--stem", action="store_true", help="input is already an isolated drum stem")
    ap.add_argument("--drumsep", action="store_true", help="split the drum stem into pieces with DrumSep (needs the drumsep extra)")
    ap.add_argument("--quantize", type=int, choices=GRIDS, metavar="{16,32}",
                    help="snap MIDI notes to a 1/16 or 1/32 grid (off by default; samples are never quantized)")
    ap.add_argument("--strength", type=float, default=100.0, help="quantize strength 0-100 %% (default 100)")
    ap.add_argument("--layers", action="store_true",
                    help="also write a multi-sample kit (velocity layers + round-robin) with an .sfz, to <out>/kit/")
    ap.add_argument("--classifier", help="label hits with a model from `drumwizard train` instead of the rules / DrumSep "
                                         "(default: the DRUMWIZARD_CLASSIFIER setting)")
    a = ap.parse_args(argv)

    from .pieces import Hit
    res = run_pipeline(a.input, a.out, a.stem, a.drumsep, a.classifier)
    out = Path(a.out)
    hits = [Hit(**h) for h in res["hits"]]
    bpm = res["bpm"]
    q = Quantize(a.quantize, a.strength) if a.quantize else None
    write_midi(hits, out / "drums.mid", bpm, tempo_map=TempoMap.from_dict(res["tempo_map"]), quantize=q)
    paths = {p.stem: p for p in (out / "samples").glob("*.wav")}
    counts = {}
    for h in hits:
        counts[h.piece] = counts.get(h.piece, 0) + 1
    print(f"{len(hits)} hits @ {bpm:.0f} bpm: {counts}" + (f"  (MIDI quantized to 1/{a.quantize}, {q.strength:.0f} %)" if q else ""))
    if a.layers:
        import soundfile as sf
        from .drumsep import load_sources
        from .kit import write_kit
        y, sr = sf.read(str(out / "drums.wav"), dtype="float32")
        regions = write_kit(y, sr, hits, out / "kit", load_sources(out / "stems") if res["drumsep"] else None)
        print(f"Kit: {out / 'kit' / 'kit.sfz'}  ({sum(len(r) for r in regions.values())} regions on {len(regions)} notes)")
    print(f"MIDI: {out / 'drums.mid'}  samples: {[p.name for p in paths.values()]}")


if __name__ == "__main__":
    main()
