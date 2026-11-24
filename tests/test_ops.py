"""Health endpoint, log rotation and the crash-loop guard."""
import logging

from fastapi.testclient import TestClient

from drumwizard import server, supervisor
from drumwizard.supervisor import RestartGuard, make_logger, main


def test_health_reports_version_uptime_jobs_and_capabilities(monkeypatch):
    monkeypatch.setattr(server, "JOBS", {"a": {"status": "done"}, "b": {"status": "done"}, "c": {"status": "error"}})
    monkeypatch.setattr(server, "_CUDA", {"available": True, "gpu": "Test GPU"})
    r = TestClient(server.app).get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok" and d["version"] and d["uptime_s"] >= 0
    assert d["jobs"] == {"total": 3, "done": 2, "error": 1}
    assert d["cuda"] is True and d["gpu"] == "Test GPU"
    assert isinstance(d["drumsep"], bool)


def test_health_without_cuda(monkeypatch):
    monkeypatch.setattr(server, "_CUDA", {"available": False, "gpu": None})
    d = TestClient(server.app).get("/health").json()
    assert d["cuda"] is False and d["gpu"] is None


def test_log_rotates_at_the_size_limit_and_keeps_three_files(tmp_path):
    path = tmp_path / "server.log"
    lg = make_logger(path, max_bytes=2000, files=3)
    for i in range(200):
        lg.info("line %d %s", i, "x" * 50)
    for h in lg.handlers:
        h.flush()
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["server.log", "server.log.1", "server.log.2"]
    assert all(p.stat().st_size <= 2200 for p in tmp_path.iterdir())
    for h in list(lg.handlers):
        lg.removeHandler(h)
        h.close()


def test_guard_waits_the_normal_delay_for_a_few_restarts():
    g = RestartGuard()
    for i in range(5):
        delay, warn = g.next_delay(i * 40.0)
        assert delay == supervisor.RESTART_DELAY and warn is None


def test_guard_backs_off_after_more_than_five_restarts_in_ten_minutes():
    g = RestartGuard()
    out = [g.next_delay(i * 35.0) for i in range(6)]
    delay, warn = out[-1]
    assert [o[1] for o in out[:5]] == [None] * 5
    assert delay == supervisor.BACKOFF and "CRASH LOOP" in warn and "6 times in 10 minutes" in warn
    # the count starts over, and a second loop backs off for longer
    out2 = [g.next_delay(300 + i * 35.0) for i in range(6)]
    assert out2[-1][0] == 2 * supervisor.BACKOFF


def test_guard_ignores_old_restarts():
    g = RestartGuard()
    for i in range(5):
        g.next_delay(i * 10.0)
    delay, warn = g.next_delay(5000.0)   # long after the others
    assert delay == supervisor.RESTART_DELAY and warn is None


def test_supervisor_logs_the_back_off_line(tmp_path, monkeypatch):
    monkeypatch.setenv("DRUMWIZARD_LOG", str(tmp_path / "server.log"))
    clock = {"t": 0.0}
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        clock["t"] += s
        if len(sleeps) == 6:
            raise KeyboardInterrupt

    def run(cmd, lg):
        lg.info("boom")
        return 1

    try:
        main(["127.0.0.1", "9999"], sleep=sleep, clock=lambda: clock["t"], run=run)
    except KeyboardInterrupt:
        pass
    for h in logging.getLogger("drumwizard.supervisor.file").handlers:
        h.flush()
    text = (tmp_path / "server.log").read_text(encoding="utf-8")
    assert sleeps[:5] == [supervisor.RESTART_DELAY] * 5 and sleeps[5] == supervisor.BACKOFF
    assert "CRASH LOOP" in text and text.count("server exited with code 1") == 6
    for h in list(logging.getLogger("drumwizard.supervisor.file").handlers):
        logging.getLogger("drumwizard.supervisor.file").removeHandler(h)
        h.close()


def test_run_once_copies_child_output_into_the_log_and_collapses_progress_bars(tmp_path):
    import sys
    lg = make_logger(tmp_path / "server.log")
    code = r"import sys; sys.stdout.write('hello\n'); sys.stdout.write('10%\r50%\r100%\n'); sys.stderr.write('oops\n'); sys.exit(3)"
    assert supervisor.run_once([sys.executable, "-c", code], lg) == 3
    for h in lg.handlers:
        h.flush()
    lines = [ln.split(" ", 2)[-1] for ln in (tmp_path / "server.log").read_text(encoding="utf-8").splitlines()]
    assert "hello" in lines and "100%" in lines and "oops" in lines and "10%" not in lines
    for h in list(lg.handlers):
        lg.removeHandler(h)
        h.close()
