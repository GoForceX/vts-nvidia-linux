#!/usr/bin/env python3
"""Native webcam -> BGR pipe -> Wine DLC inference -> MAXINE_FRAME stream."""

import argparse, contextlib, json, os, queue, signal, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREFIX = "MAXINE_FRAME "


def find_dlc(p, version):
    h = Path.home()
    roots = (
        [Path(p).expanduser()]
        if p
        else [
            h / s / "steamapps/common/VTube Studio"
            for s in (
                ".local/share/Steam",
                ".steam/steam",
                ".var/app/com.valvesoftware.Steam/.local/share/Steam",
            )
        ]
    )
    for root in roots:
        for d in [
            root,
            root / version,
            root / "VTube Studio_Data/StreamingAssets/MXTracker" / version,
        ]:
            if (
                (d / "nvARPose.dll").exists()
                and (d / "NVCVImage.dll").exists()
                and (d / "models").is_dir()
            ):
                if d.name in ("v1", "v2") and d.name != version:
                    continue
                return d.resolve()
    raise FileNotFoundError(
        "Specify --dlc /path/to/MXTracker/v2; install the free official Steam DLC first."
    )


def windows(p):
    return "Z:" + str(Path(p).resolve()).replace("/", "\\")


def read_exact(f, n):
    buf = bytearray(n)
    v = memoryview(buf)
    i = 0
    while i < n:
        k = f.readinto(v[i:])
        if not k:
            if i:
                raise EOFError("truncated raw video frame")
            return None
        i += k
    return buf


class Capture:
    def __init__(self, p, n):
        self.p = p
        self.n = n
        self.cv = threading.Condition()
        self.seq = 0
        self.frame = None
        self.done = False
        self.error = None
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        try:
            while (f := read_exact(self.p.stdout, self.n)) is not None:
                with self.cv:
                    self.frame = f
                    self.seq += 1
                    self.cv.notify_all()
        except Exception as exc:
            self.error = exc
        finally:
            with self.cv:
                self.done = True
                self.cv.notify_all()

    def latest(self, last, timeout=5):
        with self.cv:
            if not self.cv.wait_for(lambda: self.seq != last or self.done, timeout):
                raise TimeoutError("No V4L2 frames received")
            if self.seq != last:
                return self.seq, self.frame
            raise RuntimeError(f"Camera stopped: {self.error or 'see capture.log'}")


def stop(proc):
    if proc is None:
        return
    with contextlib.suppress(Exception):
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    for s in (proc.stdin, proc.stdout):
        if s:
            with contextlib.suppress(Exception):
                s.close()


# Mild, reversible frame transforms. They never synthesize missing eye pixels.
PROFILES = {
    "raw": "",
    "soft": "curves=all='0/0 0.15/0.20 0.40/0.46 0.68/0.64 1/0.86'",
    "lift": "curves=all='0/0 0.15/0.25 0.40/0.53 0.70/0.76 1/1'",
    "muted": "eq=saturation=0.55,curves=all='0/0 0.15/0.20 0.40/0.46 0.68/0.64 1/0.86'",
}


def video_filter(width, height, profile):
    filters = [f"scale={width}:{height}"]
    if PROFILES[profile]:
        filters.append(PROFILES[profile])
    return ",".join(filters)


def host(a):
    dlc = find_dlc(a.dlc, a.version)
    winpy = Path(a.winpython).expanduser().resolve()
    if not winpy.is_file():
        raise FileNotFoundError("Missing portable Windows Python: " + str(winpy))
    env = os.environ.copy()
    env["WINEPREFIX"] = str(Path(a.prefix).expanduser().resolve())
    env.setdefault("WINEDLLOVERRIDES", "dxgi,d3d11=n")
    env.setdefault("DXVK_ENABLE_NVAPI", "1")
    env.setdefault("WINEDEBUG", "-all")
    cmd = [
        a.wine,
        str(winpy),
        "-u",
        windows(ROOT / "worker.py"),
        "--width",
        str(a.width),
        "--height",
        str(a.height),
        "--filter",
        str(a.filter),
        "--pose",
        str(a.pose),
    ]
    if a.smoke:
        cmd.append("--smoke")
    worker = cap = None
    with open(a.worker_log, "w") as wlog, open(a.capture_log, "w") as clog:
        try:
            worker = subprocess.Popen(
                cmd,
                cwd=dlc,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=wlog,
                start_new_session=True,
                bufsize=0,
            )
            q = queue.Queue(maxsize=64)

            def receive():
                try:
                    for line in worker.stdout:
                        line = line.decode("utf-8", errors="replace").strip()
                        if line == "MAXINE_READY" or line.startswith(PREFIX):
                            q.put(line)
                        elif line:
                            print(line, file=sys.stderr)
                finally:
                    q.put(None)

            threading.Thread(target=receive, daemon=True).start()
            first = q.get(timeout=120)
            if first != "MAXINE_READY":
                raise RuntimeError(
                    "Worker failed initialization; see " + str(a.worker_log)
                )
            print("NVIDIA MODEL READY", file=sys.stderr, flush=True)
            if a.smoke:
                line = q.get(timeout=60)
                if not isinstance(line, str) or not line.startswith(PREFIX):
                    raise RuntimeError(
                        "Smoke inference failed; see " + str(a.worker_log)
                    )
                print(line, flush=True)
                print("SMOKE OK: real model ran on a blank frame.", file=sys.stderr)
                return 0 if worker.wait(timeout=5) == 0 else 1
            camera = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "warning"]
            if a.test_pattern:
                camera += [
                    "-re",
                    "-f",
                    "lavfi",
                    "-i",
                    f"testsrc=size={a.width}x{a.height}:rate={a.fps}",
                ]
            else:
                camera += [
                    "-f",
                    "v4l2",
                    "-framerate",
                    str(a.fps),
                    "-video_size",
                    f"{a.width}x{a.height}",
                ]
                if a.input_format:
                    camera += ["-input_format", a.input_format]
                camera += ["-i", a.device]
            camera += [
                "-an",
                "-vf",
                video_filter(a.width, a.height, a.preprocess),
                "-pix_fmt",
                "bgr24",
                "-f",
                "rawvideo",
                "-threads",
                "1",
                "pipe:1",
            ]
            cap = subprocess.Popen(
                camera,
                stdout=subprocess.PIPE,
                stderr=clog,
                start_new_session=True,
                bufsize=0,
            )
            stream = Capture(cap, a.width * a.height * 3)
            last = 0
            count = faces = 0
            start = time.monotonic()
            tick = start
            while not a.seconds or time.monotonic() - start < a.seconds:
                last, frame = stream.latest(last)
                # Raw writes may be partial; do not corrupt frame boundaries.
                view = memoryview(frame)
                while view:
                    n = worker.stdin.write(view)
                    if not n:
                        raise BrokenPipeError("Worker input closed")
                    view = view[n:]
                line = q.get(timeout=30)
                if not isinstance(line, str) or not line.startswith(PREFIX):
                    raise RuntimeError("Worker exited; see " + str(a.worker_log))
                f = json.loads(line[len(PREFIX) :])
                count += 1
                faces += int(f.get("found") is True)
                print(line, flush=True)
                now = time.monotonic()
                if now - tick >= 2:
                    print(
                        f"camera_frames={stream.seq} inference_frames={count} valid_face={faces} avg_fps={count / (now - start):.1f}",
                        file=sys.stderr,
                        flush=True,
                    )
                    tick = now
            print(
                f"RESULT profile={a.preprocess} camera_frames={stream.seq} inference_frames={count} valid_face={faces}",
                file=sys.stderr,
            )
            return 0 if count else 3
        finally:
            stop(cap)
            stop(worker)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dlc")
    p.add_argument("--version", choices=["v1", "v2"], default="v2")
    p.add_argument("--wine", default="wine")
    p.add_argument("--prefix", default="~/.local/share/vts-dlc-wine/prefix")
    p.add_argument("--winpython", default=str(ROOT / "winpython/python.exe"))
    p.add_argument("--device", default="/dev/video0")
    p.add_argument("--input-format", default="mjpeg")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--filter", type=int, default=55)
    p.add_argument("--pose", type=int, default=2)
    p.add_argument("--seconds", type=float, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--preprocess",
        choices=PROFILES,
        default="raw",
        help="Optional reversible image preprocessing; raw by default",
    )
    p.add_argument(
        "--test-pattern",
        action="store_true",
        help="Synthetic non-face video, not a camera or tracking test",
    )
    p.add_argument("--worker-log", default="worker.log")
    p.add_argument("--capture-log", default="capture.log")
    a = p.parse_args()
    if not 1 <= a.width <= 4096 or not 1 <= a.height <= 4096 or not 1 <= a.fps <= 120:
        raise ValueError("Invalid capture dimensions/FPS")
    try:
        return host(a)
    except (OSError, RuntimeError, TimeoutError, queue.Empty, ValueError) as e:
        print(
            f"NATIVE ERROR: {e!r}. Check worker.log and capture.log.", file=sys.stderr
        )
        return 1
    except KeyboardInterrupt:
        return 130


def terminate(signum, frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    sys.exit(main())
