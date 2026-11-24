r"""Keep the web UI running and own its log file.  Usage: python -m drumwizard.supervisor HOST PORT

Starts `drumwizard.server` as a child process, copies everything it prints into one rotating log
(%LOCALAPPDATA%\DrumWizard\server.log, rotated at about 5 MB, 3 files kept: server.log, .1, .2) and starts it again
RESTART_DELAY seconds after it exits. If it keeps dying (more than RESTART_LIMIT restarts in RESTART_WINDOW seconds) it
writes one clear line to the log and waits much longer between tries instead of spinning.
"""
import logging
import os
import subprocess
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_BYTES = 5 * 1024 * 1024
LOG_FILES = 3                 # server.log + 2 rotated copies
RESTART_DELAY = 30.0          # s between a crash and the next start
RESTART_LIMIT = 5             # more restarts than this ...
RESTART_WINDOW = 600.0        # ... within this many seconds triggers the back-off
BACKOFF = 600.0               # first back-off wait (s); doubles each time it triggers again, up to MAX_BACKOFF
MAX_BACKOFF = 3600.0

log = logging.getLogger("drumwizard.supervisor")


def log_path() -> Path:
    env = os.environ.get("DRUMWIZARD_LOG")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "DrumWizard" / "server.log"


def make_logger(path: Path, max_bytes: int = LOG_BYTES, files: int = LOG_FILES) -> logging.Logger:
    """Rotating file logger: the live file plus `files - 1` older ones."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h = RotatingFileHandler(path, maxBytes=max_bytes, backupCount=files - 1, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
    lg = logging.getLogger("drumwizard.supervisor.file")
    for old in list(lg.handlers):
        lg.removeHandler(old)
        old.close()
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    return lg


class RestartGuard:
    """Decides how long to wait before the next restart. Call `next_delay(now)` each time the server has exited."""

    def __init__(self, limit=RESTART_LIMIT, window=RESTART_WINDOW, delay=RESTART_DELAY, backoff=BACKOFF, max_backoff=MAX_BACKOFF):
        self.limit, self.window, self.delay, self.backoff, self.max_backoff = limit, window, delay, backoff, max_backoff
        self.times: list[float] = []
        self.level = 0

    def next_delay(self, now: float) -> tuple[float, str | None]:
        """(seconds to wait, a line for the log when backing off, else None)."""
        self.times = [t for t in self.times if now - t < self.window] + [now]
        if len(self.times) <= self.limit:
            return self.delay, None
        wait = min(self.backoff * 2 ** self.level, self.max_backoff)
        self.level += 1
        n = len(self.times)
        self.times.clear()
        return wait, (f"CRASH LOOP: the server restarted {n} times in {int(self.window // 60)} minutes. "
                      f"Backing off: next try in {int(wait // 60)} minutes. Check the lines above for the error.")


def _pump(stream, lg: logging.Logger) -> None:
    """Child output -> log, one line at a time; progress bars that redraw with \r keep only their last state."""
    buf = b""
    for chunk in iter(lambda: stream.read1(4096), b""):
        buf += chunk
        *lines, buf = buf.split(b"\n")
        for ln in lines:
            ln = ln.rstrip(b"\r").rsplit(b"\r", 1)[-1]
            if ln.strip():
                lg.info(ln.decode("utf-8", "replace"))
    if buf.strip():
        lg.info(buf.rsplit(b"\r", 1)[-1].decode("utf-8", "replace"))


def run_once(cmd: list[str], lg: logging.Logger) -> int:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
    _pump(p.stdout, lg)
    return p.wait()


def main(argv=None, sleep=time.sleep, clock=time.monotonic, run=run_once) -> None:
    a = list(sys.argv[1:] if argv is None else argv)
    host, port = (a[0] if a else "127.0.0.1"), (a[1] if len(a) > 1 else "8765")
    lg = make_logger(log_path())
    cmd = [sys.executable, "-m", "drumwizard.server", "--host", host, "--port", str(port)]
    guard = RestartGuard()
    while True:
        lg.info("starting: %s", " ".join(cmd))
        started = clock()
        code = run(cmd, lg)
        if clock() - started > RESTART_WINDOW:   # it ran fine for a long time: the crash-loop count starts over
            guard.times.clear()
            guard.level = 0
        delay, warning = guard.next_delay(clock())
        lg.info("server exited with code %s", code)
        if warning:
            lg.error(warning)
        lg.info("restarting in %d s", delay)
        sleep(delay)


if __name__ == "__main__":
    main()
