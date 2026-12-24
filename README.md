# VTS NVIDIA Linux

An unofficial, **SDK-free** Linux bridge for VTube Studio's NVIDIA Broadcast Tracker DLC (V2).

Use the original NVIDIA facial expression models already installed by Steam, even when Wine/Proton cannot capture webcam video. The bridge captures the physical webcam on Linux, runs inference against the DLC inside an isolated Wine prefix, and injects tracking parameters through VTube Studio's public API.

[中文说明](docs/README.zh-CN.md)

## Quick start

Requirements: Linux x86-64, a compatible NVIDIA RTX GPU and current proprietary driver, Wine 10+, FFmpeg, [uv](https://docs.astral.sh/uv/getting-started/installation/), and Steam's [free NVIDIA Broadcast Tracker DLC](https://store.steampowered.com/app/2178540/). VTube Studio itself can run under Proton. No CUDA Toolkit, NVIDIA Maxine SDK, NGC account, OBS virtual camera, or Windows Python installation is needed.

Clone this repository, enter its directory, and run:

```bash
git clone https://github.com/GoForceX/vts-nvidia-linux.git
cd vts-nvidia-linux
uv run vts-nvidia-linux setup
uv run vts-nvidia-linux probe --smoke
```

Setup downloads portable Windows Python, the open-source Wine CUDA/NVAPI relay, and DXVK from their pinned upstream releases (~30 MB combined). It verifies SHA-256, prepares a **dedicated** Wine prefix, and does not modify Steam or Proton. Use `setup --dry-run` to inspect the planned downloads. Install the system packages yourself; setup does not use sudo.

Check the physical webcam:

```bash
uv run vts-nvidia-linux probe --device /dev/video0
```

If the smoke probe works but webcam frames do not, inspect `v4l2-ctl --list-devices` and try `--width 640 --height 480 --input-format yuyv422`. A valid smoke result may report `found:false` because it uses a blank synthetic image; it tests inference, not face recognition. A webcam probe should report a growing `valid_face`.

Open VTube Studio, enable **plugin API access** (port 8001), and turn off internal webcam tracking. Then:

```bash
uv run vts-nvidia-linux run
```

Allow the plugin when VTS requests access. Use Ctrl+C to stop. OBS can continue streaming the Live2D output independently; it need not capture the physical camera.

## Glasses and tracking calibration

Start with automatic camera exposure. Reflection, frames and occlusion can reduce eye-observation quality, even with the NVIDIA model. Optional FFmpeg profiles are `raw` (default), `soft` (highlight compression), `lift` (shadow lift), and `muted` (reduced saturation plus highlight compression). These are experimental image transforms, not reflection removal. The NVIDIA closure-enhancement bit can be enabled via `--filter 311`.

```bash
uv run vts-nvidia-linux calibrate --kind pose-eyes --preprocess muted --filter 311
uv run vts-nvidia-linux run --preprocess muted --filter 311 --flip-yaw --link-blinks right
```

The pose-eye wizard prompts for eight states: open, left wink, right wink and both closed facing front, then both open/closed at each of two head angles. It fits a piecewise interpolation of facial expression responses and adjusts baseline/amplitude with yaw. If an eye's signal is unreliable at a calibrated angle, it stops injecting that eye's parameter rather than inventing a blink. Use the same exposure, filter and preprocessing when calibrating and running.

- `--link-blinks right`: right eye leads both eyes; falls back to the left when the right is unavailable. `left`, `either` (more sensitive), and `off` are also available. Linked mode sacrifices independent winks.
- `--left-blink-gain 1.25`: adjust closure sensitivity of the left eye without changing the right; useful in independent mode.
- `--flip-yaw`: invert only horizontal head turn. `--flip-horizontal` and `--swap-eyes` are separate options.
- `--config /path/to/config.json`: keep separate calibration files for different lighting or profiles.

There is also basic face calibration (`--kind basic`) and a four-state frontal eye wizard (`--kind eyes`).

## Diagnostics

```bash
uv run vts-nvidia-linux doctor
uv run vts-nvidia-linux probe --version v1 --smoke
uv run vts-nvidia-linux setup --download-only
uv run vts-nvidia-linux --prefix /path/to/your/existing/dedicated/prefix run
```

DLC paths are auto-detected in common Steam locations. Use `--dlc "/path/to/VTube Studio"` for a custom Steam library. Default files:

- Runtime/prefix/logs: `$XDG_DATA_HOME/vts-nvidia-linux` (normally `~/.local/share/vts-nvidia-linux`)
- Calibration and API token: `$XDG_CONFIG_HOME/vts-nvidia-linux` (normally `~/.config/vts-nvidia-linux`)

If VTS authentication is revoked, stop the bridge, remove only the token file and restart. GPU inference errors are in `logs/worker.log`, native camera errors in `logs/capture.log`. Raw tracking frames are not saved by default. Do not post logs or raw tracking data without reviewing them.

## Architecture

```
V4L2 camera -> FFmpeg/BGR24 -> latest-frame pipe
                              |
                              v
                     Wine Windows worker
                    (Steam DLC's NvARPose +
                     NVCVImage + RTX engines)
                              |
                 53 coefficients + head pose
                              v
                     local mapping + VTS API
```

The Windows worker calls the documented NvAR 0.8.7 API using ctypes. It reads a raw frame from stdin; no DirectShow, rendering window, or virtual camera is involved. The Linux process drains camera frames continuously, and inference always uses the newest complete frame rather than queuing stale frames. VTS mapping is approximate and independently implemented, not VTS's proprietary internal parameter conversion.

## Status and testing

The core V2 DLC path was exercised on a real RTX 4070 Laptop GPU, Linux, Wine 11.23, and a physical UVC camera; VTS received tracking parameters. The consolidated 0.3.0 setup has been tested for pinned runtime extraction and packaging in a GPU-free environment; prefix installation and GPU inference with this new entry point still need an RTX-machine smoke test. Other GPU/driver/OS combinations are not yet verified. Preprocessing and nonlinear calibration were developed from real observations, but do not guarantee accuracy under arbitrary glare or head orientation. The automated tests use synthetic data and mock the NVIDIA DLL/API; no model files are required.

```bash
uv run python -m unittest discover -s tests -v
```

## Third-party components

This project is independent and not endorsed by NVIDIA or VTube Studio. It **does not redistribute proprietary models, TensorRT engines, NVIDIA DLLs, or Steam content**. Install the free DLC via Steam and use it subject to its applicable terms. The setup command obtains third-party runtimes from their original publishers.

Sources: [NVIDIA Maxine AR SDK samples / API](https://github.com/NVIDIA-Maxine/Maxine-AR-SDK), [VTube Studio API](https://github.com/DenchiSoft/VTubeStudio), [nvidia-libs](https://github.com/SveSop/nvidia-libs), [DXVK](https://github.com/doitsujin/dxvk), [Python embeddable distribution](https://www.python.org/downloads/release/python-31210/). Their licenses remain applicable to the downloaded components.

The original bridge source in this repository is under the MIT license.
