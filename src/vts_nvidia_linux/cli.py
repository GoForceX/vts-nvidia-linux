"""One entry point for setup, diagnostics, capture, calibration and VTS injection."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from . import __version__
from .native import find_dlc, PROFILES
from .setup_runtime import default_data, default_config, setup


def add_camera(parser):
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--input-format", default="mjpeg")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--filter", type=int, default=55)
    parser.add_argument("--preprocess", choices=PROFILES, default="raw")
    parser.add_argument(
        "--dlc", help="VTube Studio installation or MXTracker/v2 directory"
    )
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--wine", default="wine")


def doctor(args, data, prefix):
    print(f"Runtime: {data}\nPrefix: {prefix}")
    for k in ("wine", "wineboot", "ffmpeg", "nvidia-smi"):
        print(f"{k}: {shutil.which(k) or 'missing'}")
    if shutil.which("nvidia-smi"):
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv"],
            check=False,
        )
    try:
        print("Steam DLC:", find_dlc(args.dlc, args.version))
    except FileNotFoundError as exc:
        print("DLC missing:", exc)
    print(
        "Portable Python:",
        "OK" if (data / "winpython/python.exe").is_file() else "missing",
    )
    system = prefix / "drive_c/windows/system32"
    for name in ("nvcuda.dll", "nvapi64.dll", "dxgi.dll", "d3d11.dll"):
        print(f"{name}: {'found' if (system / name).is_file() else 'missing'}")
    print(
        "Camera:", args.device, "exists" if Path(args.device).exists() else "not found"
    )
    print("Presence checks are not proof of GPU inference; run probe --smoke.")


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="vts-nvidia-linux",
        description="Unofficial Linux bridge for VTS NVIDIA DLC",
    )
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--data-dir", type=Path, default=default_data())
    p.add_argument(
        "--prefix", type=Path, help="Default: dedicated prefix under data directory"
    )
    sub = p.add_subparsers(required=True, dest="command")
    s = sub.add_parser(
        "setup",
        help="Fetch verified public runtimes and prepare a dedicated Wine prefix",
    )
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--download-only", action="store_true")
    d = sub.add_parser(
        "doctor", help="Check GPU, Wine, camera, DLC and runtime presence"
    )
    add_camera(d)
    for name in ("probe", "run", "calibrate"):
        q = sub.add_parser(name)
        add_camera(q)
        if name == "probe":
            q.add_argument("--smoke", action="store_true")
            q.add_argument("--seconds", type=float, default=15.0)
            q.add_argument(
                "--json",
                action="store_true",
                help="Show raw face data on stdout; off by default",
            )
        else:
            q.add_argument(
                "--config", type=Path, default=default_config() / "config.json"
            )
            q.add_argument("--token", type=Path, default=default_config() / "token")
            q.add_argument("--url", default="ws://127.0.0.1:8001")
            if name == "run":
                q.add_argument(
                    "--link-blinks", choices=["off", "right", "left", "either"]
                )
                q.add_argument("--flip-yaw", action="store_true")
                q.add_argument("--flip-horizontal", action="store_true")
                q.add_argument("--swap-eyes", action="store_true")
                q.add_argument("--left-blink-gain", type=float)
                q.add_argument("--right-blink-gain", type=float)
            else:
                q.add_argument(
                    "--kind",
                    choices=["pose-eyes", "eyes", "basic"],
                    default="pose-eyes",
                )
    a = p.parse_args(argv)
    data = a.data_dir.expanduser().resolve()
    prefix = a.prefix.expanduser().resolve() if a.prefix else data / "prefix"
    try:
        if a.command == "setup":
            setup(data, prefix, dry_run=a.dry_run, download_only=a.download_only)
            return 0
        if a.command == "doctor":
            doctor(a, data, prefix)
            return 0
        logs = data / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "vts_nvidia_linux.native",
            "--prefix",
            str(prefix),
            "--winpython",
            str(data / "winpython/python.exe"),
            "--wine",
            a.wine,
            "--device",
            a.device,
            "--input-format",
            a.input_format,
            "--width",
            str(a.width),
            "--height",
            str(a.height),
            "--fps",
            str(a.fps),
            "--filter",
            str(a.filter),
            "--preprocess",
            a.preprocess,
            "--version",
            a.version,
            "--worker-log",
            str(logs / "worker.log"),
            "--capture-log",
            str(logs / "capture.log"),
        ]
        if a.dlc:
            cmd.extend(["--dlc", a.dlc])
        if a.command == "probe":
            cmd.extend(["--seconds", str(a.seconds)])
            if a.smoke:
                cmd.append("--smoke")
            return subprocess.call(
                cmd, stdout=None if a.json or a.smoke else subprocess.DEVNULL
            )
        bridge = [
            sys.executable,
            "-m",
            "vts_nvidia_linux.bridge",
            "--config",
            str(a.config.expanduser().absolute()),
            "--token",
            str(a.token.expanduser().absolute()),
            "--url",
            a.url,
        ]
        if a.command == "calibrate":
            bridge.append(
                {
                    "pose-eyes": "--calibrate-pose-eyes",
                    "eyes": "--calibrate-eyes",
                    "basic": "--calibrate",
                }[a.kind]
            )
        else:
            for key in ("flip_yaw", "flip_horizontal", "swap_eyes"):
                if getattr(a, key):
                    bridge.append("--" + key.replace("_", "-"))
            for key in ("link_blinks", "left_blink_gain", "right_blink_gain"):
                if getattr(a, key) is not None:
                    bridge.extend(["--" + key.replace("_", "-"), str(getattr(a, key))])
        return subprocess.call(bridge + ["--command"] + cmd)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
