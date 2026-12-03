"""Minimal zero-dependency HTTP server + JSON API + MJPEG stream for vesida-agent."""

from __future__ import annotations

import json
import logging
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from vesida_agent.agent import VesidaAgent
from vesida_agent.config import AgentConfig

log = logging.getLogger(__name__)
_INDEX_HTML_PATH = Path(__file__).with_name("index.html")
_MAX_BODY_BYTES = 1_000_000


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_handler(agent: VesidaAgent) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            log.debug("HTTP %s - " + fmt, self.address_string(), *args)

        def _csrf_reject_reason(self) -> str | None:
            """Block cross-site writes from any browser on the observatory LAN.

            Requiring application/json forces a CORS preflight (which this server never
            answers), and a present Origin must match the Host we were addressed by.
            This is not authentication; it only stops drive-by CSRF / DNS rebinding.
            """
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return "Content-Type must be application/json"
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != (self.headers.get("Host") or ""):
                return "Cross-origin request rejected"
            return None

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length > _MAX_BODY_BYTES:
                raise ValueError(f"Request body larger than {_MAX_BODY_BYTES} bytes")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def _send_json(self, obj: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            data = json.dumps(obj, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                body = _INDEX_HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/health":
                self._send_json(agent.get_health())
            elif path == "/api/config":
                self._send_json(
                    {
                        "config": agent.cfg.to_dict(),
                        "yaml": agent.cfg.to_yaml(),
                        "config_path": str(agent.config_path) if agent.config_path else None,
                    }
                )
            elif path == "/api/windows":
                self._send_json(
                    {
                        "windows": list(agent.recent_windows),
                        "records": list(agent.recent_records),
                    }
                )
            elif path == "/api/spool":
                self._send_json(
                    {
                        "directory": str(agent.spool.root),
                        "used_mb": agent.spool.disk_usage_mb(),
                        "items": agent.spool.list_items(),
                    }
                )
            elif path.startswith("/api/spool/download/"):
                parts = path.removeprefix("/api/spool/download/").split("/", 1)
                if len(parts) != 2:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                target = agent.spool.resolve_download(parts[0], parts[1])
                if target is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                data = target.read_bytes()
                ctype = (
                    "application/json" if parts[0] == "i02" else "text/plain; charset=utf-8"
                )
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/stream.mjpg":
                self._handle_mjpeg()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def _handle_mjpeg(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            agent.preview_clients += 1
            last_seq = -1
            try:
                while True:
                    seq, frame = agent.wait_next_preview(last_seq, timeout=2.0)
                    if frame is None or seq == last_seq:
                        continue
                    last_seq = seq
                    self.wfile.write(b"--FRAME\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                agent.preview_clients = max(0, agent.preview_clients - 1)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            reason = self._csrf_reject_reason()
            if reason:
                self._send_json({"error": reason}, HTTPStatus.FORBIDDEN)
                return
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            try:
                if path == "/api/mode":
                    mode = agent.set_mode(str(body.get("mode", "")))
                    self._send_json({"mode": mode, "last_error": agent.last_error})
                elif path == "/api/source":
                    res = agent.set_data_source(
                        str(body.get("source", "")),
                        auto_start=bool(body.get("auto_start", True)),
                    )
                    self._send_json(res)
                elif path == "/api/config":
                    if "yaml" in body and isinstance(body["yaml"], str):
                        parsed = yaml.safe_load(body["yaml"])
                        new_cfg = AgentConfig.from_dict(parsed)
                    else:
                        new_cfg = AgentConfig.from_dict(body.get("config", body))
                    saved = agent.reload_config(new_cfg, persist=True)
                    self._send_json(
                        {
                            "ok": True,
                            "config": saved.to_dict(),
                            "yaml": saved.to_yaml(),
                            "mode": agent.mode,
                        }
                    )
                elif path == "/api/preview":
                    res = agent.set_preview_options(
                        crop_zoom=body.get("crop_zoom"),
                        grayscale=body.get("grayscale"),
                    )
                    self._send_json(res)
                elif path == "/api/buffer/dump":
                    last_s = body.get("last_seconds")
                    res = agent.dump_buffer_fits(
                        last_seconds=float(last_s) if last_s is not None else None
                    )
                    status = HTTPStatus.BAD_REQUEST if "error" in res else HTTPStatus.OK
                    self._send_json(res, status)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                log.exception("API error on %s", path)
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def create_web_server(
    agent: VesidaAgent, host: str | None = None, port: int | None = None
) -> ReusableThreadingHTTPServer:
    bind_host = host if host is not None else agent.cfg.web.host
    bind_port = port if port is not None else agent.cfg.web.port
    return ReusableThreadingHTTPServer((bind_host, bind_port), _make_handler(agent))
