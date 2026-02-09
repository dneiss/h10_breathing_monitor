# Breath Monitor Architecture

## Overview
A macOS CLI tool that connects to a Polar H10 chest strap via BLE, estimates breathing rate from R-R interval variability (respiratory sinus arrhythmia), and provides ambient feedback.

## File Structure
- `breath_monitor.py` — Single-file application containing all logic
- `pyproject.toml` — Dependencies and project metadata

## Key Components

### BreathEstimator
Extracts breathing rate from R-R intervals using signal processing:
1. Resamples R-R intervals to uniform 4 Hz time series
2. Bandpass filters to respiratory range (0.1-0.5 Hz / 6-30 breaths/min)
3. Finds dominant frequency via FFT

### FeedbackManager
Formats and displays terminal output with color-coded zones (optimal/elevated/high). Also updates a module-level `_shared_state` dict for the menu bar to read.

### DataLogger
Optional CSV logging of breath rate, heart rate, RMSSD, and interval count.

### BreathMenuBar
Optional macOS menu bar app using `rumps`. Shows "BR: X.X" in the menu bar title, with a dropdown showing status and target. Reads from `_shared_state` on a 5-second timer.

### BLE Connection
Uses `bleak` to connect to Polar H10 and subscribe to Heart Rate Measurement characteristic (UUID `00002a37`). Parses R-R intervals from the BLE payload.

## Threading Model
- **Default mode** (`python breath_monitor.py`): Single-threaded asyncio. No rumps imported.
- **Menu bar mode** (`--menubar`): BLE/asyncio runs in a daemon background thread. rumps runs on the main thread (required by macOS AppKit). Communication is via the `_shared_state` dict — single-key writes are atomic under CPython's GIL.

## CLI Flags
| Flag | Default | Description |
|------|---------|-------------|
| `--target` | 6.0 | Target breaths/min |
| `--warn` | 10.0 | Warning threshold |
| `--window` | 120 | Analysis window (seconds) |
| `--sound` | off | Audio alerts when breathing too fast |
| `--log` | none | CSV log file path |
| `--address` | auto | Polar H10 BLE address |
| `--menubar` | off | Show breath rate in macOS menu bar |
