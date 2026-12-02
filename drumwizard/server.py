"""Local web UI backend. Run: drumwizard-ui  (serves http://127.0.0.1:8765)"""
import io
import os
import shutil
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import soundfile as sf

from .edit import clean_hits, reslice
from .export import write_midi, write_samples
from .gm import GM_NOTES, TOM_VARIANT_NOTES, cymbal_variant_notes
from .jobs import cleanup, data_dir, keep_days, load_jobs, max_upload_bytes, save_job
from .pieces import Hit
from .tempo import Quantize, TempoMap
from .pipeline import run_pipeline

STARTED = time.time()
WORK = data_dir()
WORK.mkdir(parents=True, exist_ok=True)
JOBS: dict[str, dict] = load_jobs(WORK)   # jobs from earlier runs; ones cut off by a restart are marked failed
cleanup(WORK, JOBS)
app = FastAPI(title="Drum Wizard")


class _TooLarge(Exception):
    pass


class UploadLimit:
    """Reject an oversized upload as soon as its size is known (Content-Length) or exceeded (chunked), before it is
    all read into memory or disk. Pure ASGI so it sees the raw body."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != "/api/jobs":
            return await self.app(scope, receive, send)
        limit = max_upload_bytes()
        length = dict(scope["headers"]).get(b"content-length")
        if length and length.isdigit() and int(length) > limit:
            return await self._reject(send, limit)
        seen = 0

        async def counted():
            nonlocal seen
            msg = await receive()
            if msg["type"] == "http.request":
                seen += len(msg.get("body", b""))
                if seen > limit:
                    raise _TooLarge
            return msg

        try:
            await self.app(scope, counted, send)
        except _TooLarge:
            await self._reject(send, limit)

    @staticmethod
    async def _reject(send, limit):
        body = ('{"detail":"File too large (limit %d MB)"}' % (limit // 1048576)).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                                (b"connection", b"close")]})
        await send({"type": "http.response.body", "body": body})


app.add_middleware(UploadLimit)


def _run(job_id: str, src: Path, is_stem: bool, drumsep: bool = False):
    job = JOBS[job_id]
    try:
        job["status"] = "processing"
        save_job(WORK, job_id, job)
        job.update(**run_pipeline(src, WORK / job_id / "out", is_stem, drumsep))
        job["status"] = "done"
    except Exception as e:  # surfaced to the UI
        job.update(status="error", error=str(e))
    save_job(WORK, job_id, job)


@app.post("/api/jobs")
def create_job(file: UploadFile = File(...), is_stem: bool = Form(False), drumsep: bool = Form(False)):
    cleanup(WORK, JOBS)
    job_id = uuid.uuid4().hex[:10]
    d = WORK / job_id
    d.mkdir(parents=True)
    src = d / ("input" + Path(file.filename or "x.wav").suffix)
    with src.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    JOBS[job_id] = {"status": "queued", "name": file.filename, "created": time.time(), "is_stem": is_stem}
    save_job(WORK, job_id, JOBS[job_id])
    threading.Thread(target=_run, args=(job_id, src, is_stem, drumsep), daemon=True).start()
    return {"id": job_id}


def _job(job_id: str) -> dict:
    if job_id not in JOBS:
        raise HTTPException(404, "unknown job")
    return JOBS[job_id]


_CUDA: dict = {}


def _cuda() -> dict:
    """Whether torch sees a GPU. Looked up once (importing torch is slow) and only if torch is installed."""
    if not _CUDA:
        import importlib.util
        info = {"available": False, "gpu": None}
        if importlib.util.find_spec("torch") is not None:
            try:
                import torch
                if torch.cuda.is_available():
                    info = {"available": True, "gpu": torch.cuda.get_device_name(0)}
            except Exception:   # a broken torch install must not break /health
                pass
        _CUDA.update(info)
    return _CUDA


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version("drumwizard")
    except PackageNotFoundError:
        return "unknown"


@app.get("/health")
def health():
    import importlib.util
    by_status: dict[str, int] = {}
    for j in list(JOBS.values()):
        by_status[j.get("status", "?")] = by_status.get(j.get("status", "?"), 0) + 1
    return {"status": "ok", "version": _version(), "uptime_s": round(time.time() - STARTED, 1),
            "jobs": {"total": sum(by_status.values()), **by_status},
            "drumsep": importlib.util.find_spec("mdxnet_infer") is not None,
            "cuda": _cuda()["available"], "gpu": _cuda()["gpu"],
            "classifier": os.environ.get("DRUMWIZARD_CLASSIFIER") or None}


@app.get("/api/features")
def features():
    import importlib.util
    return {"drumsep": importlib.util.find_spec("mdxnet_infer") is not None,
            "max_upload_mb": max_upload_bytes() // 1048576, "keep_days": keep_days()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _job(job_id)
    has_ride = any(h["piece"] == "ride" for h in job.get("hits", []))
    return {**job, "default_notes": {**GM_NOTES, **cymbal_variant_notes(has_ride), **TOM_VARIANT_NOTES}}


@app.get("/api/jobs/{job_id}/audio")
def audio(job_id: str):
    _job(job_id)
    return FileResponse(WORK / job_id / "out" / "drums.wav", media_type="audio/wav")


@app.get("/api/jobs/{job_id}/samples/{piece}.wav")
def sample(job_id: str, piece: str):
    _job(job_id)
    p = WORK / job_id / "out" / "samples" / f"{Path(piece).name}.wav"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="audio/wav")


def _clean(raw: list[dict], job: dict) -> list[Hit]:
    try:
        return clean_hits(raw, job["duration"])
    except ValueError as e:
        raise HTTPException(422, str(e))


def _edited(job: dict, job_id: str, raw_hits: list[dict]):
    """(audio, sr, per-piece stems or None, hits with valid slices) for a hit list the client edited."""
    from .drumsep import load_sources
    out = WORK / job_id / "out"
    y, sr = sf.read(str(out / "drums.wav"), dtype="float32")
    sources = load_sources(out / "stems")
    return y, sr, sources, reslice(_clean(raw_hits, job), sr, len(y), grouped=bool(sources))


class SamplesReq(BaseModel):
    hits: list[dict]


@app.post("/api/jobs/{job_id}/samples")
def rebuild_samples(job_id: str, req: SamplesReq):
    """Re-slice one-shot samples after the user edits hits (relabel, add, move, delete).

    Returns the pieces that have a sample and the hit list with slices fixed for moved/new hits."""
    job = _job(job_id)
    out = WORK / job_id / "out"
    y, sr, sources, hits = _edited(job, job_id, req.hits)
    for old in (out / "samples").glob("*.wav"):
        old.unlink()
    paths = write_samples(y, sr, hits, out / "samples", sources)
    return {"pieces": list(paths), "hits": [asdict(h) for h in hits]}


class MidiReq(BaseModel):
    notes: dict[str, int]
    hits: list[dict] | None = None  # client may send an edited hit list
    bpm: float | None = None
    quantize: dict | None = None   # {"grid": 16 | 32, "strength": 0-100}; MIDI only


@app.post("/api/jobs/{job_id}/midi")
def midi(job_id: str, req: MidiReq):
    job = _job(job_id)
    notes = {**GM_NOTES, **{k: max(0, min(127, v)) for k, v in req.notes.items()}}
    hits = _clean(req.hits if req.hits is not None else job["hits"], job)
    buf = io.BytesIO()
    tmp = WORK / job_id / "tmp.mid"
    q = None
    if req.quantize:
        try:
            q = Quantize(int(req.quantize.get("grid", 16)), float(req.quantize.get("strength", 100)))
        except (ValueError, TypeError) as e:
            raise HTTPException(422, f"bad quantize setting: {e}")
    bpm = req.bpm or job["bpm"]
    # the detected tempo map stays unless the client asked for a different fixed tempo
    tmap = TempoMap.from_dict(job["tempo_map"]) if job.get("tempo_map") and abs(bpm - job["bpm"]) < 1e-6 else TempoMap.constant(bpm)
    write_midi(hits, tmp, bpm, notes, tempo_map=tmap, quantize=q)
    buf.write(tmp.read_bytes())
    return Response(buf.getvalue(), media_type="audio/midi",
                    headers={"Content-Disposition": 'attachment; filename="drums.mid"'})


class TruthReq(BaseModel):
    hits: list[dict]


@app.post("/api/jobs/{job_id}/truth")
def save_truth(job_id: str, req: TruthReq):
    """Keep the corrected hit list with its audio as a training / evaluation example (not expired like jobs are)."""
    from .truth import save_example
    job = _job(job_id)
    hits = _clean(req.hits, job)
    path = save_example(WORK / job_id, job, hits)
    return {"path": str(path), "hits": len(hits)}


class KitReq(BaseModel):
    notes: dict[str, int] = {}
    hits: list[dict] | None = None


@app.post("/api/jobs/{job_id}/kit")
def kit(job_id: str, req: KitReq):
    """Velocity-layer kit as a zip: kit.sfz plus samples/*.wav (soft/med/hard, round-robin), mapped to the MIDI notes."""
    import zipfile
    from .kit import write_kit
    job = _job(job_id)
    y, sr, sources, hits = _edited(job, job_id, req.hits if req.hits is not None else job["hits"])
    notes = {**GM_NOTES, **{k: max(0, min(127, v)) for k, v in req.notes.items()}}
    d = WORK / job_id / "kit"
    shutil.rmtree(d, ignore_errors=True)
    write_kit(y, sr, hits, d, sources, notes, name=Path(job.get("name") or "kit").stem)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(d).as_posix())
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="drumwizard-kit.zip"'})


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="ui")


def main():
    import argparse
    import uvicorn
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1", help="use a Tailscale IP or 0.0.0.0 for phone access")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()

    def sweep():   # jobs older than DRUMWIZARD_KEEP_DAYS (7) are deleted, also while the server keeps running
        while True:
            time.sleep(3600)
            cleanup(WORK, JOBS)
    threading.Thread(target=sweep, daemon=True).start()
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
