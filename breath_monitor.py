#!/usr/bin/env python3
"""
Breath Rate Monitor using Polar H10
====================================
Connects to a Polar H10 chest strap via BLE, extracts breathing rate
from R-R interval variability (respiratory sinus arrhythmia), and
provides ambient visual/audio feedback when breathing is too fast.

Requirements:
    pip install bleak numpy scipy

Usage:
    python breath_monitor.py

Optional arguments:
    --target 6.0        Target breaths per minute (default: 6.0)
    --warn 10.0         Warning threshold breaths per minute (default: 10.0)
    --window 60         Analysis window in seconds (default: 60)
    --sound             Enable audio alerts (default: off)
    --log breathlog.csv Log data to CSV file
    --address XX:XX:XX  Specify H10 MAC address (otherwise auto-discovers)
"""

import asyncio
import argparse
import csv
import os
import subprocess
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

# --- Shared State (for menu bar) ---
# Simple dict updated by FeedbackManager, read by BreathMenuBar.
# Single-key writes are atomic under CPython's GIL.
_shared_state = {
    "breath_rate": None,
    "heart_rate": None,
    "rmssd": None,
    "status": "Starting...",
}

# --- BLE Constants ---
# Polar H10 Heart Rate Measurement characteristic UUID
HR_MEASUREMENT_UUID = "00002a37-0000-1000-8000-00805f9b34fb"

# --- Signal Processing ---


class BreathEstimator:
    """Estimates breathing rate from R-R intervals using RSA."""

    def __init__(self, window_sec: float = 60.0):
        self.window_sec = window_sec
        self.rr_timestamps: deque[float] = deque()  # monotonic timestamps
        self.rr_intervals: deque[float] = deque()  # in milliseconds
        self.last_breath_rate: float | None = None

    def add_rr(self, rr_ms: float, timestamp: float):
        """Add an R-R interval with its timestamp."""
        self.rr_timestamps.append(timestamp)
        self.rr_intervals.append(rr_ms)
        # Trim to window
        cutoff = timestamp - self.window_sec
        while self.rr_timestamps and self.rr_timestamps[0] < cutoff:
            self.rr_timestamps.popleft()
            self.rr_intervals.popleft()

    def estimate(self) -> dict:
        """
        Estimate breathing rate from the current window of R-R intervals.

        Returns dict with:
            - breath_rate: breaths per minute (or None if insufficient data)
            - heart_rate: average heart rate in bpm
            - rmssd: HRV metric (root mean square of successive differences)
            - n_intervals: number of R-R intervals in window
        """
        rr = np.array(self.rr_intervals)
        n = len(rr)

        result = {
            "breath_rate": None,
            "heart_rate": None,
            "rmssd": None,
            "n_intervals": n,
        }

        if n < 20:
            return result

        # Heart rate from mean R-R
        mean_rr = np.mean(rr)
        result["heart_rate"] = 60000.0 / mean_rr

        # RMSSD (HRV metric)
        diffs = np.diff(rr)
        result["rmssd"] = float(np.sqrt(np.mean(diffs**2)))

        # --- Extract respiratory rate ---
        # Resample R-R intervals to uniform 4 Hz time series
        fs = 4.0  # resampling frequency
        cumulative_time = np.cumsum(rr) / 1000.0  # seconds
        cumulative_time -= cumulative_time[0]
        total_duration = cumulative_time[-1]

        if total_duration < 15:
            return result

        t_uniform = np.arange(0, total_duration, 1.0 / fs)
        if len(t_uniform) < 16:
            return result

        rr_resampled = np.interp(t_uniform, cumulative_time, rr)

        # Detrend (remove mean)
        rr_resampled -= np.mean(rr_resampled)

        # Bandpass filter: 0.1 - 0.5 Hz (6 - 30 breaths/min)
        nyq = fs / 2.0
        low = 0.1 / nyq
        high = 0.5 / nyq
        # Clamp to valid range
        high = min(high, 0.99)

        try:
            b, a = butter(2, [low, high], btype="band")
            filtered = filtfilt(b, a, rr_resampled)
        except Exception:
            return result

        # Find dominant frequency using FFT
        n_fft = len(filtered)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
        fft_mag = np.abs(np.fft.rfft(filtered))

        # Only look in respiratory range
        mask = (freqs >= 0.1) & (freqs <= 0.5)
        if not np.any(mask):
            return result

        resp_freqs = freqs[mask]
        resp_mag = fft_mag[mask]
        peak_idx = np.argmax(resp_mag)
        resp_freq = resp_freqs[peak_idx]

        result["breath_rate"] = resp_freq * 60.0  # convert Hz to breaths/min
        self.last_breath_rate = result["breath_rate"]

        return result


# --- Feedback ---


class FeedbackManager:
    """Provides ambient feedback based on breathing rate."""

    RESET = "\033[0m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    CLEAR_LINE = "\033[2K\r"

    def __init__(self, target_bpm: float, warn_bpm: float, sound: bool = False):
        self.target = target_bpm
        self.warn = warn_bpm
        self.sound = sound
        self.last_alert_time = 0.0
        self.alert_cooldown = 30.0  # seconds between audio alerts

    def _update_shared_state(self, data: dict):
        """Update shared state dict for menu bar consumption."""
        br = data.get("breath_rate")
        hr = data.get("heart_rate")
        _shared_state["breath_rate"] = br
        _shared_state["heart_rate"] = hr
        _shared_state["rmssd"] = data.get("rmssd")
        if br is None:
            _shared_state["status"] = (
                f"Collecting ({data.get('n_intervals', 0)} intervals)"
            )
        elif br <= self.target + 1:
            _shared_state["status"] = "Optimal"
        elif br <= self.warn:
            _shared_state["status"] = "Elevated"
        else:
            _shared_state["status"] = "High"

    def display(self, data: dict):
        """Update the terminal display with current metrics."""
        self._update_shared_state(data)

        br = data.get("breath_rate")
        hr = data.get("heart_rate")
        rmssd = data.get("rmssd")
        n = data.get("n_intervals", 0)

        now = datetime.now().strftime("%H:%M:%S")

        if br is None:
            status = f"{self.YELLOW}● Collecting data ({n} intervals)...{self.RESET}"
            print(f"{self.CLEAR_LINE}[{now}] {status}", end="", flush=True)
            return

        # Determine zone
        if br <= self.target + 1:
            color = self.GREEN
            zone = "◆ OPTIMAL"
            bar = self._bar(br)
        elif br <= self.warn:
            color = self.YELLOW
            zone = "▲ ELEVATED"
            bar = self._bar(br)
        else:
            color = self.RED
            zone = "■ HIGH"
            bar = self._bar(br)
            self._maybe_alert()

        hr_str = f"HR:{hr:.0f}" if hr else "HR:--"
        rmssd_str = f"HRV:{rmssd:.0f}ms" if rmssd else "HRV:--"

        line = (
            f"{self.CLEAR_LINE}[{now}] "
            f"{color}{self.BOLD}{zone}{self.RESET} "
            f"Breath: {color}{br:.1f}/min{self.RESET} "
            f"(target: {self.target:.0f}) "
            f"{bar} "
            f"| {hr_str} {rmssd_str}"
        )
        print(line, end="", flush=True)

    def _bar(self, br: float) -> str:
        """Visual bar showing breath rate relative to target."""
        max_display = 20.0
        target_pos = int((self.target / max_display) * 20)
        current_pos = int((min(br, max_display) / max_display) * 20)

        bar = list("·" * 20)
        bar[min(target_pos, 19)] = "│"

        if current_pos <= target_pos:
            color = self.GREEN
        elif br <= self.warn:
            color = self.YELLOW
        else:
            color = self.RED

        for i in range(min(current_pos, 20)):
            bar[i] = "█"

        return f"[{color}{''.join(bar)}{self.RESET}]"

    def _maybe_alert(self):
        """Play a gentle alert sound if enabled and cooldown has passed."""
        if not self.sound:
            return
        now = time.monotonic()
        if now - self.last_alert_time > self.alert_cooldown:
            self.last_alert_time = now
            subprocess.Popen(
                ["afplay", "/System/Library/Sounds/Tink.aiff"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


# --- CSV Logger ---


class DataLogger:
    """Logs breathing data to CSV."""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.file = None
        self.writer = None

    def open(self):
        file_exists = os.path.exists(self.filepath)
        self.file = open(self.filepath, "a", newline="")
        self.writer = csv.writer(self.file)
        if not file_exists:
            self.writer.writerow(
                ["timestamp", "breath_rate", "heart_rate", "rmssd", "n_intervals"]
            )

    def log(self, data: dict):
        if self.writer:
            self.writer.writerow(
                [
                    datetime.now().isoformat(),
                    f"{data.get('breath_rate', ''):.2f}"
                    if data.get("breath_rate")
                    else "",
                    f"{data.get('heart_rate', ''):.1f}"
                    if data.get("heart_rate")
                    else "",
                    f"{data.get('rmssd', ''):.1f}" if data.get("rmssd") else "",
                    data.get("n_intervals", 0),
                ]
            )
            self.file.flush()

    def close(self):
        if self.file:
            self.file.close()


# --- Menu Bar ---


class BreathMenuBar:
    """macOS menu bar app showing breath rate via rumps."""

    def __init__(self, target_bpm: float):
        import rumps

        self.target = target_bpm
        self.app = rumps.App("BreathMonitor", title="BR: --")
        self.status_item = rumps.MenuItem("Status: Starting...")
        self.target_item = rumps.MenuItem(f"Target: {self.target:.0f} bpm")
        self.app.menu = [self.status_item, self.target_item, None]

        timer = rumps.Timer(self._update, 5)
        timer.start()

    def _update(self, _):
        br = _shared_state["breath_rate"]
        if br is not None:
            self.app.title = f"BR: {br:.1f}"
        else:
            self.app.title = "BR: --"
        self.status_item.title = f"Status: {_shared_state['status']}"

    def run(self):
        self.app.run()


# --- BLE Connection ---


def parse_hr_measurement(data: bytearray) -> list[int]:
    """
    Parse a BLE Heart Rate Measurement characteristic value.
    Returns list of R-R intervals in milliseconds.
    """
    flags = data[0]
    hr_format_16bit = flags & 0x01
    rr_present = (flags >> 4) & 0x01

    offset = 1
    if hr_format_16bit:
        offset += 2  # 16-bit HR
    else:
        offset += 1  # 8-bit HR

    # Skip energy expended if present
    if (flags >> 3) & 0x01:
        offset += 2

    rr_intervals = []
    if rr_present:
        while offset + 1 < len(data):
            rr_raw = int.from_bytes(data[offset : offset + 2], "little")
            # Convert from 1/1024 seconds to milliseconds
            rr_ms = (rr_raw / 1024.0) * 1000.0
            rr_intervals.append(rr_ms)
            offset += 2

    return rr_intervals


async def find_polar_h10(address: str | None = None) -> str:
    """Discover or verify a Polar H10 device."""
    from bleak import BleakScanner

    print("Scanning for Polar H10...", flush=True)

    if address:
        device = await BleakScanner.find_device_by_address(address, timeout=10)
        if device:
            print(f"Found device at {address}: {device.name}")
            return address
        else:
            print(f"Device {address} not found. Scanning for any Polar H10...")

    devices = await BleakScanner.discover(timeout=10)
    for d in devices:
        name = d.name or ""
        if "polar h10" in name.lower():
            print(f"Found: {d.name} ({d.address})")
            return d.address

    print("\nNo Polar H10 found. Make sure:")
    print("  1. The strap is wet and worn on your chest")
    print("  2. Bluetooth is enabled")
    print("  3. The H10 is not connected to another app")
    sys.exit(1)


async def run_monitor(args):
    """Main monitoring loop."""
    from bleak import BleakClient

    address = await find_polar_h10(args.address)

    estimator = BreathEstimator(window_sec=args.window)
    feedback = FeedbackManager(
        target_bpm=args.target,
        warn_bpm=args.warn,
        sound=args.sound,
    )

    logger = None
    if args.log:
        logger = DataLogger(args.log)
        logger.open()
        print(f"Logging to {args.log}")

    last_update = 0.0
    update_interval = 30.0  # update display every 30 seconds

    def on_hr_data(sender, data: bytearray):
        nonlocal last_update
        now = time.monotonic()
        rr_list = parse_hr_measurement(data)

        for rr_ms in rr_list:
            # Basic sanity check: RR between 300ms (200bpm) and 2000ms (30bpm)
            if 300 < rr_ms < 2000:
                estimator.add_rr(rr_ms, now)

        # Throttle display updates
        if now - last_update >= update_interval:
            last_update = now
            result = estimator.estimate()
            feedback.display(result)
            if logger:
                logger.log(result)

    print(f"\nConnecting to {address}...")

    try:
        async with BleakClient(address, timeout=30) as client:
            print("Connected! Starting breath monitoring...")
            print(
                f"Target: {args.target:.0f} breaths/min | "
                f"Warning: >{args.warn:.0f} breaths/min"
            )
            print(f"Window: {args.window}s | Collecting initial data...\n")

            await client.start_notify(HR_MEASUREMENT_UUID, on_hr_data)

            # Keep running until Ctrl+C
            try:
                while True:
                    await asyncio.sleep(1)
            except asyncio.CancelledError:
                pass
            finally:
                await client.stop_notify(HR_MEASUREMENT_UUID)

    except Exception as e:
        print(f"\nConnection error: {e}")
        print("Try: ensure H10 is on and not connected to another app.")
    finally:
        if logger:
            logger.close()
        print("\n\nMonitoring stopped.")


def main():
    parser = argparse.ArgumentParser(description="Breath rate monitor using Polar H10")
    parser.add_argument(
        "--target",
        type=float,
        default=6.0,
        help="Target breaths per minute (default: 6.0)",
    )
    parser.add_argument(
        "--warn",
        type=float,
        default=10.0,
        help="Warning threshold breaths/min (default: 10.0)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=120,
        help="Analysis window in seconds (default: 120)",
    )
    parser.add_argument(
        "--sound",
        action="store_true",
        help="Enable audio alert when breathing too fast",
    )
    parser.add_argument(
        "--log",
        type=str,
        default=None,
        help="Log data to CSV file (e.g., breathlog.csv)",
    )
    parser.add_argument(
        "--address",
        type=str,
        default=None,
        help="Polar H10 MAC address (auto-discovers if omitted)",
    )
    parser.add_argument(
        "--menubar", action="store_true", help="Show breath rate in macOS menu bar"
    )

    args = parser.parse_args()

    print("=" * 55)
    print("  Breath Rate Monitor — Polar H10")
    print("=" * 55)
    print("  Press Ctrl+C to stop\n")

    if args.menubar:
        import threading

        def _run_ble():
            try:
                asyncio.run(run_monitor(args))
            except KeyboardInterrupt:
                pass

        ble_thread = threading.Thread(target=_run_ble, daemon=True)
        ble_thread.start()

        menu_bar = BreathMenuBar(target_bpm=args.target)
        menu_bar.run()
    else:
        try:
            asyncio.run(run_monitor(args))
        except KeyboardInterrupt:
            print("\n\nStopped by user.")


if __name__ == "__main__":
    main()
