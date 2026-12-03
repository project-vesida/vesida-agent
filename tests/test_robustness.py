"""Regression tests for worker lifecycle and error isolation."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from vesida_agent.agent import VesidaAgent
from vesida_agent.capture.synthetic import SyntheticFrameSource
from vesida_agent.config import AgentConfig


def _agent(tmp_path: Path, *, realtime: bool = True) -> VesidaAgent:
    cfg = AgentConfig(node_id="ROBUST")
    cfg.camera.backend = "synthetic"
    cfg.camera.width = 128
    cfg.camera.height = 128
    cfg.camera.frame_mode = "raw"
    cfg.stack.window_seconds = 0.2
    cfg.spool.directory = str(tmp_path / "spool")
    return VesidaAgent(
        cfg,
        frame_source_factory=lambda c, ts: SyntheticFrameSource(c, ts, realtime_pace=realtime),
    )


def _reduce_threads() -> int:
    return sum(t.name == "vesida-reduce" and t.is_alive() for t in threading.enumerate())


def test_reducer_survives_failing_window(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    calls = {"n": 0}
    orig = agent.runner.reduce_window

    def flaky(frames):  # first window raises (e.g. disk full while spooling)
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("disk full")
        return orig(frames)

    agent.runner.reduce_window = flaky
    try:
        agent.set_mode("RUNNING")
        deadline = time.monotonic() + 10
        while agent.windows_processed < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert agent.windows_failed == 1
        assert agent.windows_processed >= 1
        assert _reduce_threads() == 1
    finally:
        agent.shutdown()


def test_slow_reducer_does_not_leak_into_next_generation(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    orig = agent.runner.reduce_window

    def slow(frames):
        time.sleep(6.5)  # longer than the 5 s join timeout
        return orig(frames)

    agent.runner.reduce_window = slow
    try:
        agent.set_mode("RUNNING")
        time.sleep(0.8)
        agent.set_mode("IDLE")
        agent.set_mode("RUNNING")
        time.sleep(7.0)  # detached old reducer finishes its window and must exit
        assert _reduce_threads() == 1
    finally:
        agent.shutdown()


def test_capture_failure_enters_error_instead_of_spinning(tmp_path: Path) -> None:
    class Broken(SyntheticFrameSource):
        def capture(self, include_preview: bool = False):
            raise RuntimeError("camera unplugged")

    agent = _agent(tmp_path)
    agent._source_factory = lambda c, ts: Broken(c, ts)
    agent._MAX_CONSECUTIVE_CAPTURE_ERRORS = 3
    try:
        agent.set_mode("RUNNING")
        deadline = time.monotonic() + 5
        while agent.mode != "ERROR" and time.monotonic() < deadline:
            time.sleep(0.05)
        assert agent.mode == "ERROR"
        assert "camera unplugged" in (agent.last_error or "")
    finally:
        agent.shutdown()

