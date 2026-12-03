"""Pluggable time source interface (NTP today, GNSS PPS I-05 later)."""

from __future__ import annotations

import contextlib
import re
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from vesida_agent.config import TimingConfig

# Modified Julian Date of the Unix epoch (1970-01-01T00:00:00 UTC)
_MJD_UNIX_EPOCH = 40587.0
_SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True)
class TimeSyncStatus:
    source: str
    synchronized: bool
    pps_locked: bool = False
    stratum: int | None = None
    server: str | None = None
    offset_ms: float | None = None
    jitter_ms: float | None = None
    root_distance_ms: float | None = None
    healthy: bool = False
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TimeSource(Protocol):
    """Abstract clock source used to stamp frames (I-01 DATE-OBS / I-05)."""

    def now_utc(self) -> datetime: ...

    def mid_exposure_utc(self, capture_end_utc: datetime, exptime_s: float) -> datetime: ...

    def format_date_obs(self, dt: datetime) -> str: ...

    def to_mjd(self, dt: datetime) -> float: ...

    def status(self) -> TimeSyncStatus: ...


def format_iso_utc(dt: datetime) -> str:
    """Format a UTC datetime as I-01 DATE-OBS (YYYY-MM-DDThh:mm:ss.ffffff)."""
    utc = dt.astimezone(UTC)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.%f")


def datetime_to_mjd(dt: datetime) -> float:
    """Convert a UTC datetime to Modified Julian Date without Astropy overhead per frame."""
    utc = dt.astimezone(UTC)
    return _MJD_UNIX_EPOCH + (utc.timestamp() / _SECONDS_PER_DAY)


def _parse_duration_ms(value: str) -> float | None:
    """Parse systemd duration strings like '-52.175ms', '1.739ms', '234us', '0.5s'."""
    m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(ns|us|µs|ms|s)\b", value)
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2)
    scale = {"ns": 1e-6, "us": 1e-3, "µs": 1e-3, "ms": 1.0, "s": 1000.0}[unit]
    return num * scale


def parse_timesync_status(output: str) -> dict[str, Any]:
    """Parse `timedatectl timesync-status` key-value output."""
    parsed: dict[str, Any] = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip().lower()
        val = v.strip()
        if key == "server":
            parsed["server"] = val
        elif key == "stratum":
            with contextlib.suppress(ValueError):
                parsed["stratum"] = int(val)
        elif key == "offset":
            parsed["offset_ms"] = _parse_duration_ms(val)
        elif key == "jitter":
            parsed["jitter_ms"] = _parse_duration_ms(val)
        elif key == "root distance":
            parsed["root_distance_ms"] = _parse_duration_ms(val)
        elif key == "reference":
            parsed["reference"] = val
    return parsed


def parse_chrony_tracking(output: str) -> dict[str, Any]:
    """Parse `chronyc tracking` output when chrony is installed."""
    parsed: dict[str, Any] = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip().lower()
        val = v.strip()
        if key == "reference id":
            parsed["server"] = val
        elif key == "stratum":
            with contextlib.suppress(ValueError):
                parsed["stratum"] = int(val)
        elif key == "system time":
            m = re.match(r"([0-9.]+)\s+seconds\s+(fast|slow)", val)
            if m:
                sign = 1.0 if m.group(2) == "fast" else -1.0
                parsed["offset_ms"] = sign * float(m.group(1)) * 1000.0
        elif key == "root dispersion":
            m = re.match(r"([0-9.]+)\s+seconds", val)
            if m:
                parsed["root_distance_ms"] = float(m.group(1)) * 1000.0
    return parsed


class SystemNtpTimeSource:
    """UTC time source backed by the OS NTP daemon (chrony or systemd-timesyncd)."""

    def __init__(self, max_offset_ms: float = 50.0, poll_interval_s: float = 10.0) -> None:
        self.max_offset_ms = max_offset_ms
        self.poll_interval_s = poll_interval_s
        self._lock = threading.Lock()
        self._cached: TimeSyncStatus | None = None
        self._last_poll = 0.0
        self._refreshing = False
        self._first_probe = threading.Event()

    def now_utc(self) -> datetime:
        return datetime.now(UTC)

    def mid_exposure_utc(self, capture_end_utc: datetime, exptime_s: float) -> datetime:
        return capture_end_utc - timedelta(seconds=0.5 * exptime_s)

    def format_date_obs(self, dt: datetime) -> str:
        return format_iso_utc(dt)

    def to_mjd(self, dt: datetime) -> float:
        return datetime_to_mjd(dt)

    def _run_cmd(self, cmd: list[str]) -> str | None:
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            return None
        return None

    def _probe(self) -> TimeSyncStatus:
        # 1. Check chrony first (preferred when installed, especially for future PPS)
        chrony_out = self._run_cmd(["chronyc", "tracking"])
        if chrony_out:
            info = parse_chrony_tracking(chrony_out)
            stratum = info.get("stratum")
            synced = stratum is not None and 0 < stratum < 16
            offset_ms = info.get("offset_ms")
            healthy = synced and (offset_ms is None or abs(offset_ms) <= self.max_offset_ms)
            return TimeSyncStatus(
                source="ntp:chrony",
                synchronized=synced,
                pps_locked=False,
                stratum=stratum,
                server=info.get("server"),
                offset_ms=offset_ms,
                root_distance_ms=info.get("root_distance_ms"),
                healthy=healthy,
                detail="chrony tracking active" if healthy else "chrony offset/sync degraded",
            )

        # 2. Fallback to systemd-timesyncd via timedatectl
        show_out = self._run_cmd(["timedatectl", "show", "-p", "NTPSynchronized", "--value"])
        synced = (show_out or "").strip().lower() == "yes"
        ts_out = self._run_cmd(["timedatectl", "timesync-status"])
        info = parse_timesync_status(ts_out) if ts_out else {}
        offset_ms = info.get("offset_ms")
        healthy = synced and (offset_ms is None or abs(offset_ms) <= self.max_offset_ms)
        detail = (
            "NTP synchronized"
            if healthy
            else (
                f"NTP offset {offset_ms:.1f} ms exceeds {self.max_offset_ms:.1f} ms"
                if synced and offset_ms is not None
                else "NTP not synchronized"
            )
        )
        return TimeSyncStatus(
            source="ntp:timesyncd",
            synchronized=synced,
            pps_locked=False,
            stratum=info.get("stratum"),
            server=info.get("server"),
            offset_ms=offset_ms,
            jitter_ms=info.get("jitter_ms"),
            root_distance_ms=info.get("root_distance_ms"),
            healthy=healthy,
            detail=detail,
        )

    def status(self) -> TimeSyncStatus:
        """Return the cached sync status; never blocks a caller on chronyc/timedatectl.

        `status()` is called once per captured frame. Probing runs subprocesses with
        up to 2 s timeout each, so a stale cache is refreshed on a background thread
        instead of stalling the capture loop (which would drop frames every poll).
        """
        now = time.monotonic()
        with self._lock:
            cached = self._cached
            stale = cached is None or (now - self._last_poll) >= self.poll_interval_s
            if stale and not self._refreshing:
                self._refreshing = True
                self._last_poll = now
                threading.Thread(target=self._refresh, name="timesync-probe", daemon=True).start()
        if cached is not None:
            return cached
        # Very first call: wait briefly for the initial probe instead of returning nothing.
        self._first_probe.wait(timeout=7.0)
        with self._lock:
            return self._cached or TimeSyncStatus(
                source="ntp:unknown", synchronized=False, detail="time sync status pending"
            )

    def _refresh(self) -> None:
        try:
            st = self._probe()
        except Exception as exc:  # pragma: no cover - defensive
            st = TimeSyncStatus(source="ntp:unknown", synchronized=False, detail=f"probe failed: {exc}")
        with self._lock:
            self._cached = st
            self._refreshing = False
        self._first_probe.set()


class GnssPpsTimeSource(SystemNtpTimeSource):
    """Placeholder for future I-05 GNSS PPS hardware time source.

    Inherits NTP UTC stamping for now and explicitly marks `pps_locked=False`
    until a GPIO PPS receiver + chrony refclock is wired.
    """

    def _probe(self) -> TimeSyncStatus:
        base = super()._probe()
        return TimeSyncStatus(
            source="gnss_pps:stub",
            synchronized=base.synchronized,
            pps_locked=False,
            stratum=base.stratum,
            server=base.server,
            offset_ms=base.offset_ms,
            jitter_ms=base.jitter_ms,
            root_distance_ms=base.root_distance_ms,
            healthy=False,
            detail="GNSS PPS not yet connected (falling back to NTP clock)",
        )


def build_time_source(cfg: TimingConfig) -> TimeSource:
    if cfg.source == "gnss_pps":
        return GnssPpsTimeSource(
            max_offset_ms=cfg.max_offset_ms,
            poll_interval_s=cfg.poll_interval_s,
        )
    return SystemNtpTimeSource(
        max_offset_ms=cfg.max_offset_ms,
        poll_interval_s=cfg.poll_interval_s,
    )
