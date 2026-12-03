from __future__ import annotations

import threading
import time
from datetime import UTC, datetime

from vesida_agent.config import TimingConfig
from vesida_agent.timing import (
    GnssPpsTimeSource,
    SystemNtpTimeSource,
    TimeSyncStatus,
    build_time_source,
    datetime_to_mjd,
    format_iso_utc,
    parse_chrony_tracking,
    parse_timesync_status,
)


def test_iso_and_mjd_conversion() -> None:
    dt = datetime(2026, 12, 3, 12, 0, 0, 500000, tzinfo=UTC)
    assert format_iso_utc(dt) == "2026-12-03T12:00:00.500000"
    # 2026-12-03T12:00:00 UTC is MJD 61377.5
    mjd = datetime_to_mjd(dt)
    assert abs(mjd - (61377.5 + 0.5 / 86400.0)) < 1e-8


def test_mid_exposure_timestamp() -> None:
    src = SystemNtpTimeSource()
    end = datetime(2026, 12, 3, 10, 0, 1, 0, tzinfo=UTC)
    mid = src.mid_exposure_utc(end, exptime_s=0.04)
    assert format_iso_utc(mid) == "2026-12-03T10:00:00.980000"


def test_parse_timesync_status() -> None:
    sample = """
       Server: 192.33.96.102 (2.debian.pool.ntp.org)
      Stratum: 1
Root distance: 1.739ms (max: 5s)
       Offset: -52.175ms
       Jitter: 43.910ms
"""
    parsed = parse_timesync_status(sample)
    assert parsed["stratum"] == 1
    assert abs(parsed["offset_ms"] - (-52.175)) < 1e-6
    assert abs(parsed["jitter_ms"] - 43.910) < 1e-6
    assert abs(parsed["root_distance_ms"] - 1.739) < 1e-6


def test_parse_chrony_tracking() -> None:
    sample = """
Reference ID    : C0216066 (ntp.example)
Stratum         : 2
System time     : 0.000123456 seconds slow of NTP time
Root dispersion : 0.001200000 seconds
"""
    parsed = parse_chrony_tracking(sample)
    assert parsed["stratum"] == 2
    assert abs(parsed["offset_ms"] - (-0.123456)) < 1e-6
    assert abs(parsed["root_distance_ms"] - 1.2) < 1e-6


def test_gnss_stub_marks_pps_unlocked() -> None:
    src = build_time_source(TimingConfig(source="gnss_pps"))
    assert isinstance(src, GnssPpsTimeSource)
    st = src.status()
    assert st.pps_locked is False
    assert st.source == "gnss_pps:stub"


def test_stale_status_refreshes_in_background() -> None:
    """status() is called per frame: a stale cache must not block on chronyc/timedatectl."""

    class SlowProbe(SystemNtpTimeSource):
        def __init__(self) -> None:
            super().__init__(poll_interval_s=0.0)
            self.probes = 0
            self.release = threading.Event()
            self.release.set()

        def _probe(self) -> TimeSyncStatus:
            self.probes += 1
            self.release.wait(timeout=5)
            return TimeSyncStatus(source="ntp:test", synchronized=True, detail=f"probe {self.probes}")

    src = SlowProbe()
    first = src.status()  # very first call waits for the initial probe
    assert first.detail == "probe 1"

    src.release.clear()  # next probe hangs like a stuck chronyc
    t0 = time.monotonic()
    for _ in range(25):
        assert src.status().detail == "probe 1"  # cached value, no blocking
    assert time.monotonic() - t0 < 0.5
    deadline = time.monotonic() + 2
    while src.probes < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert src.probes == 2  # exactly one refresh in flight

    src.release.set()
    deadline = time.monotonic() + 5
    while src.status().detail == "probe 1" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert src.status().detail.startswith("probe ")
    assert src.status().detail != "probe 1"
