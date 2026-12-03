"""VesidaAgent runtime coordinator: single-camera capture, in-RAM stacking, spooling, and live preview."""

from __future__ import annotations

import contextlib
import copy
import logging
import math
import queue
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from vesida_agent.buffer import FrameRingBuffer
from vesida_agent.capture import CapturedFrame, FrameSource, build_frame_source
from vesida_agent.config import AgentConfig
from vesida_agent.health import collect_host_health
from vesida_agent.pipeline_runner import PipelineRunner, WindowReductionResult
from vesida_agent.scheduler import evaluate_schedule
from vesida_agent.spool import LocalSpool
from vesida_agent.timing import TimeSource, build_time_source

log = logging.getLogger(__name__)

try:
    import simplejpeg
except ImportError:  # pragma: no cover - installed on Pi via APT
    simplejpeg = None


class VesidaAgent:
    """Coordinates one OpTA node: capture thread -> in-RAM stack queue -> opta-pipeline thread."""

    def __init__(
        self,
        cfg: AgentConfig,
        *,
        config_path: str | Path | None = None,
        frame_source_factory: Any = None,
        time_source: TimeSource | None = None,
    ) -> None:
        self.cfg = cfg
        self.config_path = Path(config_path) if config_path else None
        self._source_factory = frame_source_factory or build_frame_source
        self.time_source: TimeSource = time_source or build_time_source(cfg.timing)
        self.ring_buffer = FrameRingBuffer(
            retention_seconds=cfg.buffer.retention_seconds,
            max_ram_mb=cfg.buffer.max_ram_mb,
        )
        self.runner = PipelineRunner(cfg)
        self.spool = LocalSpool(cfg)

        self._ctrl_lock = threading.RLock()
        # One stop event per worker generation: a worker that outlives its join timeout
        # keeps seeing *its own* stop flag set and can never attach to the next generation.
        self._stop_worker = threading.Event()
        self._stop_worker.set()
        self._shutdown_event = threading.Event()

        self.mode = "IDLE"  # "IDLE" | "BENCH" | "RUNNING" | "ERROR"
        self.last_error: str | None = None
        self.started_at = time.monotonic()
        self._saved_hw_cfg: AgentConfig | None = None
        self.last_wcs: dict[str, Any] | None = None

        self._source: FrameSource | None = None
        self._capture_thread: threading.Thread | None = None
        self._reduce_thread: threading.Thread | None = None
        self._sched_thread: threading.Thread | None = None
        self._window_queue: queue.Queue[list[CapturedFrame] | None] = queue.Queue(
            maxsize=max(1, cfg.stack.max_queued_windows)
        )

        # Live preview / focus bench state
        self._preview_cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._preview_seq = 0
        self.preview_crop_zoom = 1
        self.preview_grayscale = False
        self.preview_clients = 0

        # Telemetry counters
        self.frames_captured = 0
        self.windows_submitted = 0
        self.windows_processed = 0
        self.windows_dropped = 0
        self.windows_failed = 0
        self.capture_errors = 0
        self.tracklets_total = 0
        self.measured_fps = 0.0
        self.sharpness = 0.0
        self.focus_fom = 0
        self.last_exposure_us = 0
        self.last_gain = 0.0
        self.current_batch_len = 0
        self.reducing_active = False
        self.reducing_started_at = 0.0
        self.recent_windows: deque[dict[str, Any]] = deque(maxlen=25)
        self.recent_records: deque[dict[str, Any]] = deque(maxlen=100)

    def start_scheduler_loop(self) -> None:
        if self._sched_thread and self._sched_thread.is_alive():
            return
        self._sched_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._sched_thread.start()

    def _scheduler_loop(self) -> None:
        while not self._shutdown_event.is_set():
            try:
                if self.cfg.schedule.mode in {"always", "twilight"} and self.mode != "BENCH":
                    sched = evaluate_schedule(self.cfg.site, self.cfg.schedule)
                    if sched.should_observe and self.mode == "ERROR":
                        log.warning("Scheduler retrying observation after error: %s", self.last_error)
                        self.set_mode("IDLE")
                        self.set_mode("RUNNING")
                    elif sched.should_observe and self.mode == "IDLE":
                        log.info("Scheduler starting observation: %s", sched.reason)
                        self.set_mode("RUNNING")
                    elif not sched.should_observe and self.mode == "RUNNING":
                        log.info("Scheduler pausing observation: %s", sched.reason)
                        self.set_mode("IDLE")
            except Exception:
                log.exception("Scheduler tick error")
            self._shutdown_event.wait(timeout=15.0)

    def set_mode(self, new_mode: str) -> str:
        new_mode = new_mode.upper()
        if new_mode not in {"IDLE", "BENCH", "RUNNING"}:
            raise ValueError("mode must be IDLE, BENCH, or RUNNING")

        with self._ctrl_lock:
            if new_mode == self.mode:
                return self.mode
            self._stop_workers_locked()
            self.last_error = None

            if new_mode == "IDLE":
                self.mode = "IDLE"
                return self.mode

            try:
                stop = threading.Event()
                self._stop_worker = stop
                wq: queue.Queue[list[CapturedFrame] | None] = queue.Queue(
                    maxsize=max(1, self.cfg.stack.max_queued_windows)
                )
                self._window_queue = wq
                src = self._source_factory(self.cfg, self.time_source)
                self._source = src
                src.start()
                self.mode = new_mode

                if new_mode == "RUNNING":
                    self._reduce_thread = threading.Thread(
                        target=self._reduce_loop, args=(stop, wq), name="vesida-reduce", daemon=True
                    )
                    self._reduce_thread.start()

                self._capture_thread = threading.Thread(
                    target=self._capture_loop, args=(stop, src, wq), name="vesida-capture", daemon=True
                )
                self._capture_thread.start()
            except Exception as exc:
                log.exception("Failed to enter mode %s", new_mode)
                self._stop_workers_locked()
                self.mode = "ERROR"
                self.last_error = f"{type(exc).__name__}: {exc}"
            return self.mode

    def _stop_workers_locked(self) -> None:
        self._stop_worker.set()
        with contextlib.suppress(queue.Full):
            self._window_queue.put_nowait(None)
        for th, timeout in ((self._capture_thread, 3.0), (self._reduce_thread, 5.0)):
            if th and th.is_alive():
                th.join(timeout=timeout)
                if th.is_alive():
                    # Thread is still busy (e.g. a long reduction); it exits on its own
                    # because its private stop event stays set.
                    log.warning("%s did not stop within %.0fs; detaching", th.name, timeout)
        self._capture_thread = None
        self._reduce_thread = None
        if self._source is not None:
            try:
                self._source.stop()
            except Exception:
                log.exception("Error stopping frame source")
            self._source = None
        self.current_batch_len = 0
        self.measured_fps = 0.0

    def reload_config(self, new_cfg: AgentConfig, *, persist: bool = True) -> AgentConfig:
        new_cfg.validate()
        with self._ctrl_lock:
            prev_mode = self.mode
            camera_changed = new_cfg.camera != self.cfg.camera
            timing_changed = new_cfg.timing != self.cfg.timing

            if persist and self.config_path is not None:
                new_cfg.save(self.config_path)

            self.cfg = new_cfg
            if timing_changed:
                self.time_source = build_time_source(new_cfg.timing)
            self.ring_buffer.reconfigure(
                retention_seconds=new_cfg.buffer.retention_seconds,
                max_ram_mb=new_cfg.buffer.max_ram_mb,
            )
            self.runner.update_config(new_cfg)
            self.spool.update_config(new_cfg)

            if prev_mode in {"BENCH", "RUNNING"}:
                if camera_changed or timing_changed:
                    self.set_mode("IDLE")
                    self.set_mode(prev_mode)
                elif self._source is not None:
                    self._source.update_controls(
                        ae_enable=new_cfg.camera.ae_enable,
                        exposure_us=new_cfg.camera.exposure_us,
                        analogue_gain=new_cfg.camera.analogue_gain,
                        fps=new_cfg.camera.fps,
                    )
            return self.cfg

    def set_preview_options(
        self, *, crop_zoom: int | None = None, grayscale: bool | None = None
    ) -> dict[str, Any]:
        if crop_zoom in {1, 2, 4}:
            self.preview_crop_zoom = crop_zoom
        if grayscale is not None:
            self.preview_grayscale = bool(grayscale)
        return {"crop_zoom": self.preview_crop_zoom, "grayscale": self.preview_grayscale}

    def dump_buffer_fits(self, last_seconds: float | None = None) -> dict[str, Any]:
        frames = self.ring_buffer.snapshot(last_seconds=last_seconds)
        if not frames:
            return {"error": "In-RAM ring buffer is currently empty"}
        clip_dir = self.spool.save_fits_clip(frames)
        return {"clip_dir": str(clip_dir), "frames": len(frames)}

    def _compute_sharpness(self, img: np.ndarray) -> float:
        gray = img[:, :, 1] if img.ndim == 3 else img
        h, w = gray.shape
        cy, cx = h // 2, w // 2
        hh, hw = min(140, h // 4), min(180, w // 4)
        patch = gray[cy - hh : cy + hh, cx - hw : cx + hw].astype(np.float32)
        if patch.shape[0] < 4 or patch.shape[1] < 4:
            return 0.0
        gx = patch[:, 2:] - patch[:, :-2]
        gy = patch[2:, :] - patch[:-2, :]
        return float((np.mean(gx * gx) + np.mean(gy * gy)) * 0.5)

    def _encode_preview(self, frame: CapturedFrame) -> bytes | None:
        if simplejpeg is None:
            return None
        if frame.preview_bgr is not None:
            arr = frame.preview_bgr
            colorspace = "BGR"
        else:
            norm = np.clip((frame.raw_u16.astype(np.float32) / 4095.0) * 255.0, 0, 255).astype(
                np.uint8
            )
            arr = np.repeat(norm[:, :, None], 3, axis=2)
            colorspace = "RGB"

        h, w, _ = arr.shape
        zoom = self.preview_crop_zoom
        if zoom > 1:
            cw, ch = max(64, w // zoom), max(64, h // zoom)
            x0, y0 = (w - cw) // 2, (h - ch) // 2
            view = np.ascontiguousarray(arr[y0 : y0 + ch, x0 : x0 + cw])
        else:
            view = np.ascontiguousarray(arr)

        self.sharpness = self._compute_sharpness(view)
        if self.preview_grayscale:
            g = view[:, :, 1]
            mono = np.ascontiguousarray(np.repeat(g[:, :, None], 3, axis=2))
            return simplejpeg.encode_jpeg(
                mono, quality=self.cfg.web.jpeg_quality, colorspace="RGB"
            )
        return simplejpeg.encode_jpeg(
            view, quality=self.cfg.web.jpeg_quality, colorspace=colorspace
        )

    _MAX_CONSECUTIVE_CAPTURE_ERRORS = 50

    def _capture_loop(
        self,
        stop: threading.Event,
        src: FrameSource,
        wq: queue.Queue[list[CapturedFrame] | None],
    ) -> None:
        batch: list[CapturedFrame] = []
        t_last = time.monotonic()
        fps_ema = 0.0
        consecutive_errors = 0

        while not stop.is_set():
            want_preview = self.mode == "BENCH" or self.preview_clients > 0
            try:
                frame = src.capture(include_preview=want_preview)
                consecutive_errors = 0
            except Exception as exc:
                if stop.is_set():
                    break
                consecutive_errors += 1
                self.capture_errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                # Log the first error with traceback, then only every 25th (protects SD card/journal)
                if consecutive_errors == 1:
                    log.exception("Capture error")
                elif consecutive_errors % 25 == 0:
                    log.error("Capture still failing (%d consecutive): %s", consecutive_errors, exc)
                if consecutive_errors >= self._MAX_CONSECUTIVE_CAPTURE_ERRORS:
                    log.error("Giving up on frame source; entering ERROR (scheduler will retry)")
                    self.mode = "ERROR"
                    return
                time.sleep(0.2)
                continue

            now = time.monotonic()
            dt = max(now - t_last, 1e-4)
            t_last = now
            fps_ema = (1.0 / dt) if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * (1.0 / dt))
            self.measured_fps = fps_ema
            self.frames_captured += 1
            self.focus_fom = frame.focus_fom
            self.last_exposure_us = int(round(frame.exptime_s * 1e6))
            self.last_gain = frame.analogue_gain

            # Keep in-RAM ring buffer populated (strip heavy preview copy before buffering)
            if frame.preview_bgr is not None and want_preview:
                jpeg = self._encode_preview(frame)
                if jpeg is not None:
                    with self._preview_cond:
                        self._latest_jpeg = jpeg
                        self._preview_seq += 1
                        self._preview_cond.notify_all()
                frame.preview_bgr = None
            elif want_preview:
                jpeg = self._encode_preview(frame)
                if jpeg is not None:
                    with self._preview_cond:
                        self._latest_jpeg = jpeg
                        self._preview_seq += 1
                        self._preview_cond.notify_all()

            self.ring_buffer.append(frame)

            if self.mode == "RUNNING":
                batch.append(frame)
                self.current_batch_len = len(batch)
                target_n = self.cfg.stack.window_frame_count(self.cfg.camera.fps)
                if len(batch) >= target_n:
                    ready = batch
                    batch = []
                    self.current_batch_len = 0
                    try:
                        wq.put_nowait(ready)
                        self.windows_submitted += 1
                    except queue.Full:
                        self.windows_dropped += 1
                        log.warning(
                            "Reduction queue full (max=%d); dropped window of %d frames",
                            self.cfg.stack.max_queued_windows,
                            len(ready),
                        )

    def _reduce_loop(
        self, stop: threading.Event, wq: queue.Queue[list[CapturedFrame] | None]
    ) -> None:
        while not stop.is_set():
            try:
                frames = wq.get(timeout=0.5)
            except queue.Empty:
                continue
            if frames is None:
                break
            # A single bad window (pipeline bug, disk full, I/O error) must never
            # kill the reducer: otherwise the queue fills and every later window is
            # silently dropped while the UI still shows RUNNING.
            try:
                self._reduce_one(frames)
            except Exception as exc:
                self.windows_failed += 1
                self.last_error = f"reduce: {type(exc).__name__}: {exc}"
                log.exception("Window reduction/spooling failed; continuing")

    def _reduce_one(self, frames: list[CapturedFrame]) -> None:
        self.reducing_active = True
        self.reducing_started_at = time.monotonic()
        try:
            res: WindowReductionResult = self.runner.reduce_window(frames)
        finally:
            self.reducing_active = False
        self.windows_processed += 1
        if res.wcs_summary is not None:
            self.last_wcs = res.wcs_summary
        self.recent_windows.appendleft(res.summary_dict())
        if res.tracklets:
            self.tracklets_total += res.tracklet_count
            for rec in res.records:
                self.recent_records.appendleft(rec)
            self.spool.save_detection(
                window_id=res.window_id,
                tracklets=res.tracklets,
                records=res.records,
                frames=frames,
            )

    def wait_next_preview(self, last_seq: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        with self._preview_cond:
            self._preview_cond.wait_for(
                lambda: self._preview_seq != last_seq or self._shutdown_event.is_set(),
                timeout=timeout,
            )
            return self._preview_seq, self._latest_jpeg

    def set_data_source(self, source: str, *, auto_start: bool = True) -> dict[str, Any]:
        """Toggle cleanly between hardware camera (IMX462/Picamera2) and Synthetic Data mode.

        Synthetic Data mode runs in-memory without overwriting the saved hardware config
        on disk, so switching back or restarting restores the hardware camera cleanly.
        """
        source = source.lower()
        if source not in {"hardware", "synthetic"}:
            raise ValueError("source must be 'hardware' or 'synthetic'")

        with self._ctrl_lock:
            if source == "synthetic":
                if self.cfg.camera.backend != "synthetic":
                    self._saved_hw_cfg = copy.deepcopy(self.cfg)
                synth_cfg = copy.deepcopy(self.cfg)
                synth_cfg.camera.backend = "synthetic"
                synth_cfg.camera.width = 1024
                synth_cfg.camera.height = 1024
                synth_cfg.camera.frame_mode = "bin2x2"
                synth_cfg.camera.fps = 25.0
                synth_cfg.camera.exposure_us = 25000
                synth_cfg.stack.window_seconds = 1.0
                synth_cfg.stack.stacking_enabled = False
                synth_cfg.stack.shared_window_wcs = True
                synth_cfg.stack.pointing.radius_deg = 2.2
                synth_cfg.stack.pointing.mag_limit = 11.5
                self.last_wcs = None
                self.reload_config(synth_cfg, persist=False)
                if auto_start:
                    self.set_mode("RUNNING")
            else:
                if self._saved_hw_cfg is not None:
                    hw_cfg = copy.deepcopy(self._saved_hw_cfg)
                    self._saved_hw_cfg = None
                elif self.config_path is not None and self.config_path.exists():
                    hw_cfg = AgentConfig.load(self.config_path)
                    hw_cfg.camera.backend = "picamera2"
                else:
                    hw_cfg = copy.deepcopy(self.cfg)
                    hw_cfg.camera.backend = "picamera2"
                self.last_wcs = None
                self.reload_config(hw_cfg, persist=False)
                if auto_start:
                    self.set_mode("BENCH")

            return {
                "source": "synthetic" if self.cfg.camera.backend == "synthetic" else "hardware",
                "mode": self.mode,
                "backend": self.cfg.camera.backend,
                "camera_num": self.cfg.camera.camera_num,
            }

    @staticmethod
    def _radec_to_altaz(
        ra_deg: float, dec_deg: float, lat_deg: float, lon_deg: float, mjd: float
    ) -> tuple[float, float]:
        """Fast spherical RA/Dec -> (Az, El) in degrees from UTC MJD."""
        # GMST approximation accurate to ~0.01 deg (plenty for dashboard pointing reticle)
        d = mjd - 51544.5
        gmst_deg = (280.46061837 + 360.98564736629 * d) % 360.0
        lst_deg = (gmst_deg + lon_deg) % 360.0
        ha = math.radians((lst_deg - ra_deg) % 360.0)
        lat = math.radians(lat_deg)
        dec = math.radians(dec_deg)
        sin_alt = math.sin(dec) * math.sin(lat) + math.cos(dec) * math.cos(lat) * math.cos(ha)
        alt = math.asin(max(-1.0, min(1.0, sin_alt)))
        cos_alt = max(math.cos(alt), 1e-9)
        sin_az = -math.cos(dec) * math.sin(ha) / cos_alt
        cos_az = (math.sin(dec) - math.sin(alt) * math.sin(lat)) / (cos_alt * max(math.cos(lat), 1e-9))
        az = math.degrees(math.atan2(sin_az, cos_az)) % 360.0
        return round(az, 1), round(math.degrees(alt), 1)

    def get_health(self) -> dict[str, Any]:
        target_frames = self.cfg.stack.window_frame_count(self.cfg.camera.fps)
        last_win = self.recent_windows[0] if self.recent_windows else None
        now_dt = self.time_source.now_utc()
        now_mjd = self.time_source.to_mjd(now_dt)

        eff_w = (
            self.cfg.camera.width // 2
            if self.cfg.camera.frame_mode == "bin2x2"
            else self.cfg.camera.width
        )
        eff_h = (
            self.cfg.camera.height // 2
            if self.cfg.camera.frame_mode == "bin2x2"
            else self.cfg.camera.height
        )
        wcs = self.last_wcs
        px_scale = (
            wcs["pixel_scale_arcsec"]
            if wcs and wcs.get("pixel_scale_arcsec")
            else self.cfg.stack.pointing.pixel_scale_arcsec
        )
        fov_w = round((eff_w * px_scale) / 3600.0, 2)
        fov_h = round((eff_h * px_scale) / 3600.0, 2)

        if wcs and wcs.get("solved"):
            pt_ra = float(wcs["ra_deg"])
            pt_dec = float(wcs["dec_deg"])
            pt_src = "wcs-locked"
        elif self.cfg.stack.pointing.enabled or self.cfg.camera.backend == "synthetic":
            pt_ra = float(self.cfg.stack.pointing.ra_deg)
            pt_dec = float(self.cfg.stack.pointing.dec_deg)
            pt_src = "configured"
        else:
            d = now_mjd - 51544.5
            pt_ra = round((280.46061837 + 360.98564736629 * d + self.cfg.site.longitude_deg) % 360.0, 3)
            pt_dec = round(float(self.cfg.site.latitude_deg), 3)
            pt_src = "zenith"

        pt_az, pt_el = self._radec_to_altaz(
            pt_ra, pt_dec, self.cfg.site.latitude_deg, self.cfg.site.longitude_deg, now_mjd
        )

        return {
            "node_id": self.cfg.node_id,
            "site_name": self.cfg.site.name,
            "mode": self.mode,
            "active_source": "synthetic" if self.cfg.camera.backend == "synthetic" else "hardware",
            "utc_iso": self.time_source.format_date_obs(now_dt),
            "utc_mjd": round(now_mjd, 6),
            "last_error": self.last_error,
            "uptime_s": round(time.monotonic() - self.started_at, 1),
            "camera": {
                "backend": self.cfg.camera.backend,
                "camera_num": self.cfg.camera.camera_num,
                "instrume": (
                    self._source.instrume
                    if self._source
                    else (
                        "synthetic-12bit"
                        if self.cfg.camera.backend == "synthetic"
                        else (self.cfg.camera.instrume or f"imx462/cam{self.cfg.camera.camera_num}")
                    )
                ),
                "frame_mode": self.cfg.camera.frame_mode,
                "effective_resolution": [eff_w, eff_h],
                "bit_depth": self.cfg.camera.bit_depth,
                "target_fps": self.cfg.camera.fps,
                "measured_fps": round(self.measured_fps, 2),
                "exposure_us": self.last_exposure_us or self.cfg.camera.exposure_us,
                "analogue_gain": round(self.last_gain or self.cfg.camera.analogue_gain, 2),
                "ae_enable": self.cfg.camera.ae_enable,
                "focus_fom": self.focus_fom,
                "sharpness": round(self.sharpness, 2),
            },
            "optics": {
                "pixel_scale_arcsec": round(float(px_scale), 2),
                "fov_deg": [fov_w, fov_h],
                "pointing": {
                    "ra_deg": round(pt_ra, 3),
                    "dec_deg": round(pt_dec, 3),
                    "az_deg": pt_az,
                    "el_deg": pt_el,
                    "source": pt_src,
                },
                "calibration": {
                    "wcs_solved": bool(wcs and wcs.get("solved")),
                    "n_stars": wcs["n_stars"] if wcs else 0,
                    "rms_arcsec": wcs["rms_arcsec"] if wcs else None,
                    "accuracy_ok": wcs["accuracy_ok"] if wcs else None,
                    "roll_deg": wcs["roll_deg"] if wcs else None,
                    "lens_model": wcs["lens_model"] if wcs else "static TAN (uncalibrated)",
                    "sip_a1": wcs["sip_a1"] if wcs else 0.0,
                    "sip_a2": wcs["sip_a2"] if wcs else 0.0,
                    "dark_frame": "none",
                    "flat_frame": "none",
                    "background": "2D mesh (64 px)",
                },
            },
            "pipeline": {
                "mode": self.cfg.stack.mode,
                "stacking_enabled": self.cfg.stack.stacking_enabled,
                "shared_window_wcs": self.cfg.stack.shared_window_wcs,
                "window_seconds": self.cfg.stack.window_seconds,
                "window_target_frames": target_frames,
                "current_batch_frames": self.current_batch_len,
                "reducing_active": self.reducing_active,
                "reducing_elapsed_s": (
                    round(time.monotonic() - self.reducing_started_at, 1)
                    if self.reducing_active
                    else 0.0
                ),
                "queued_windows": self._window_queue.qsize(),
                "frames_captured": self.frames_captured,
                "windows_submitted": self.windows_submitted,
                "windows_processed": self.windows_processed,
                "windows_dropped": self.windows_dropped,
                "windows_failed": self.windows_failed,
                "capture_errors": self.capture_errors,
                "tracklets_total": self.tracklets_total,
                "last_window": last_win,
            },
            "buffer": self.ring_buffer.stats().to_dict(),
            "timing": self.time_source.status().to_dict(),
            "schedule": evaluate_schedule(self.cfg.site, self.cfg.schedule).to_dict(),
            "spool": {
                "directory": str(self.spool.root),
                "used_mb": self.spool.disk_usage_mb(),
                "max_disk_mb": self.cfg.spool.max_disk_mb,
                "items_count": len(self.spool.list_items(limit=200)),
            },
            "preview": {
                "crop_zoom": self.preview_crop_zoom,
                "grayscale": self.preview_grayscale,
                "clients": self.preview_clients,
            },
            "host": collect_host_health(self.spool.root),
        }

    def shutdown(self) -> None:
        self._shutdown_event.set()
        with self._ctrl_lock:
            self._stop_workers_locked()
            self.mode = "IDLE"
        with self._preview_cond:
            self._preview_cond.notify_all()
