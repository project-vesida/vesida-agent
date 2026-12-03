"""Regression tests for the web write guard (CSRF / DNS rebinding)."""

from __future__ import annotations

import http.client
import threading
import urllib.error
import urllib.request
from pathlib import Path

from vesida_agent.agent import VesidaAgent
from vesida_agent.capture.synthetic import SyntheticFrameSource
from vesida_agent.config import AgentConfig
from vesida_agent.web import create_web_server


def _agent(tmp_path: Path) -> VesidaAgent:
    cfg = AgentConfig(node_id="GUARD")
    cfg.camera.backend = "synthetic"
    cfg.camera.width = 128
    cfg.camera.height = 128
    cfg.camera.frame_mode = "raw"
    cfg.stack.window_seconds = 0.2
    cfg.spool.directory = str(tmp_path / "spool")
    return VesidaAgent(
        cfg,
        frame_source_factory=lambda c, ts: SyntheticFrameSource(c, ts, realtime_pace=False),
    )


def test_web_rejects_cross_site_writes(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    httpd = create_web_server(agent, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(headers: dict[str, str]) -> int:
        req = urllib.request.Request(
            f"{base}/api/mode", data=b'{"mode": "BENCH"}', headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status
        except urllib.error.HTTPError as err:
            return err.code

    try:
        # Browser "simple request" (no preflight) as a malicious page would send it
        assert post({"Content-Type": "text/plain"}) == 403
        assert post({"Content-Type": "application/json", "Origin": "http://evil.example"}) == 403
        # Oversized body is refused from Content-Length alone, before it is read
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
        conn.putrequest("POST", "/api/mode")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", "2000000")
        conn.endheaders(b'{"mode": "BENCH"}')
        assert conn.getresponse().status == 400
        conn.close()
        assert agent.mode == "IDLE"
        # Same-origin JSON as the bundled UI sends it
        same_origin = base.removeprefix("http://")
        assert post({"Content-Type": "application/json", "Origin": f"http://{same_origin}"}) == 200
        assert agent.mode == "BENCH"
    finally:
        httpd.shutdown()
        httpd.server_close()
        agent.shutdown()
