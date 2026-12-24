"""Bridge orchestration, calibration prompts and frame ingestion."""

import argparse
import asyncio
import contextlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

from .mapping import Mapper, calibration, eye_calibration, pose_eye_model, valid
from .vts_api import VTS

PREFIX = "MAXINE_FRAME "


class Source:
    def __init__(self):
        self.latest = None
        self.stamp = 0.0
        self.seq = 0
        self.done = False
        self.error = None

    async def drain(self, reader):
        try:
            while line := await reader.readline():
                line = line.decode(errors="replace").strip()
                if not line.startswith(PREFIX):
                    if line:
                        print(line, file=sys.stderr)
                    continue
                try:
                    f = json.loads(line[len(PREFIX) :])
                except ValueError:
                    continue
                self.latest = f if valid(f) else {"found": False}
                self.stamp = time.monotonic()
                self.seq += 1
        finally:
            self.done = True

    async def collect(self, seconds=2.0):
        frames = []
        last = self.seq
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            if self.done:
                raise RuntimeError("NVIDIA process exited")
            if self.seq != last:
                last = self.seq
                if valid(self.latest):
                    frames.append(self.latest)
            await asyncio.sleep(0.01)
        return frames


async def wait_for_face(src, timeout=120):
    print("Waiting for a valid camera frame…", file=sys.stderr)
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if src.done:
            raise RuntimeError("Tracking source ended before calibration")
        if valid(src.latest) and time.monotonic() - src.stamp < 0.25:
            return
        await asyncio.sleep(0.05)
    raise RuntimeError("No valid face received for calibration")


async def run_eye_calibration(src, cfg, path):
    await wait_for_face(src)
    stages = []
    for prompt in (
        "自然睁双眼，平视摄像头",
        "只闭你的左眼（不是屏幕左侧），右眼保持自然睁开",
        "只闭你的右眼，左眼保持自然睁开",
        "自然闭双眼",
    ):
        await asyncio.to_thread(input, prompt + "；准备好按回车，保持 3 秒：")
        await asyncio.sleep(0.35)
        stages.append(await src.collect(2.4))
    cfg["eye_calibration"] = eye_calibration(*stages)
    cfg.pop("pose_eye_calibration", None)
    cfg["swap_eyes"] = False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print("Independent eye calibration saved:", path)


async def run_pose_eye_calibration(src, cfg, path):
    await wait_for_face(src)
    prompts = [
        "正对相机、自然睁双眼",
        "正对相机、仅闭自己的左眼",
        "正对相机、仅闭自己的右眼",
        "正对相机、闭双眼",
        "头向左转约20度，双眼自然睁开",
        "保持上一头部角度，闭双眼",
        "头向右转约20度，双眼自然睁开",
        "保持上一头部角度，闭双眼",
    ]
    stages = []
    for prompt in prompts:
        await asyncio.to_thread(input, prompt + "；准备好按回车，保持3秒：")
        await asyncio.sleep(0.35)
        stages.append(await src.collect(2.4))
    base, posecal = pose_eye_model(*stages)
    cfg["eye_calibration"] = base
    cfg["pose_eye_calibration"] = posecal
    cfg["swap_eyes"] = False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print("Pose-dependent eye calibration saved:", path)


async def run_calibration(src, cfg, path):
    await wait_for_face(src)
    sets = []
    for prompt in [
        "戴好眼镜，面向摄像头，自然睁眼闭嘴（按回车后保持2秒）",
        "自然闭双眼（按回车后保持2秒）",
        "自然张嘴（按回车后保持2秒）",
    ]:
        await asyncio.to_thread(input, prompt + " ")
        sets.append(await src.collect())
    cfg["calibration"] = calibration(*sets)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
    print("Calibration saved:", path)


async def drive(src, mapper, url, tokenfile, fps=60):
    import websockets

    while not src.done:
        async with websockets.connect(url, open_timeout=3) as ws:
            vts = VTS(ws)
            await vts.auth(tokenfile)
            limits = await vts.setup_params(mapper.custom)
            print(
                "VTS connected; tracking parameters available:",
                ", ".join(sorted(limits)),
                file=sys.stderr,
            )
            lastseq = -1
            params = {}
            last_send = 0.0
            while not src.done:
                now = time.monotonic()
                fresh = now - src.stamp < 0.25 and valid(src.latest)
                if not fresh:
                    mapper.reset()
                    params = {}
                    lastseq = -1
                elif src.seq != lastseq:
                    params = mapper.map(src.latest, now)
                    lastseq = src.seq
                if now - last_send >= 1 / fps:
                    await vts.inject(params, limits, bool(fresh))
                    last_send = now
                await asyncio.sleep(0.003)
            # VTS releases injection after a second without refresh.
            with contextlib.suppress(Exception):
                await vts.inject({}, limits, False)


def synthetic_frame(t):
    expr = [0.0] * 53
    expr[10] = expr[11] = 0.8 if t % 3 < 0.18 else 0.02
    expr[26] = 0.3 * (1 + math.sin(t * 3))
    expr[45] = expr[46] = 0.25
    a = 0.2 * math.sin(t)
    return {
        "found": True,
        "expr": expr,
        "q": [0, math.sin(a / 2), 0, math.cos(a / 2)],
        "box": [0.3, 0.25, 0.4, 0.5],
    }


async def synthetic(src):
    start = time.monotonic()
    try:
        while True:
            t = time.monotonic() - start
            src.latest = synthetic_frame(t) if t % 8 < 7 else {"found": False}
            src.stamp = time.monotonic()
            src.seq += 1
            await asyncio.sleep(1 / 30)
    finally:
        src.done = True


async def main(a):
    cfgpath = Path(a.config).expanduser()
    cfg = json.loads(cfgpath.read_text()) if cfgpath.exists() else {}
    if a.swap_eyes:
        cfg["swap_eyes"] = True
    if a.flip_horizontal:
        cfg["flip_horizontal"] = True
    if a.flip_yaw:
        cfg.setdefault("signs", {})["FaceAngleX"] = -1
    if a.link_blinks is not None:
        cfg["blink_link"] = a.link_blinks
    if a.left_blink_gain is not None or a.right_blink_gain is not None:
        gains = list(cfg.get("blink_gain", [1.0, 1.0]))
        if a.left_blink_gain is not None:
            gains[0] = a.left_blink_gain
        if a.right_blink_gain is not None:
            gains[1] = a.right_blink_gain
        cfg["blink_gain"] = gains
    src = Source()
    proc = None
    if a.demo:
        if a.calibrate or a.calibrate_eyes or a.calibrate_pose_eyes:
            raise ValueError("Cannot calibrate using synthetic mode")
        task = asyncio.create_task(synthetic(src))
    else:
        if not a.command:
            raise ValueError("Provide --command /path/to/run_expressionapp_webcam.sh")
        cmd = a.command[:]
        if cmd[0] == "--":
            cmd.pop(0)
        if not cmd:
            raise ValueError("Missing SDK executable")
        binary = Path(cmd[0]).expanduser().absolute()
        env = os.environ.copy()
        env.update(MAXINE_VTS_BRIDGE="1", MAXINE_VTS_CAMERA=str(a.camera))
        proc = await asyncio.create_subprocess_exec(
            str(binary),
            *cmd[1:],
            stdout=asyncio.subprocess.PIPE,
            env=env,
            start_new_session=True,
        )
        task = asyncio.create_task(src.drain(proc.stdout))
    try:
        if a.calibrate_pose_eyes:
            await run_pose_eye_calibration(src, cfg, cfgpath)
        elif a.calibrate_eyes:
            await run_eye_calibration(src, cfg, cfgpath)
        elif a.calibrate:
            await run_calibration(src, cfg, cfgpath)
        elif a.preview:
            last = -1
            mapper = Mapper(cfg)
            while not src.done:
                if src.seq != last:
                    last = src.seq
                    print(json.dumps(mapper.map(src.latest)), flush=True)
                await asyncio.sleep(0.1)
        else:
            while not src.done:
                try:
                    await drive(
                        src, Mapper(cfg), a.url, Path(a.token).expanduser(), a.fps
                    )
                except (OSError, asyncio.TimeoutError) as exc:
                    print("VTS connection unavailable; retrying:", exc, file=sys.stderr)
                    await asyncio.sleep(2)
                except Exception as exc:
                    # Only transient websocket disconnects should retry; API errors should surface.
                    from websockets.exceptions import ConnectionClosed

                    if isinstance(exc, ConnectionClosed):
                        print("VTS disconnected; retrying", file=sys.stderr)
                        await asyncio.sleep(2)
                    else:
                        raise
        if proc and src.done:
            rc = await proc.wait()
            if rc:
                raise RuntimeError(f"NVIDIA capture process exited: {rc}")
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        if proc and proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), 3)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="~/.config/maxine-vts/config.json")
    p.add_argument("--token", default="~/.config/maxine-vts/token")
    p.add_argument("--url", default="ws://127.0.0.1:8001")
    p.add_argument("--fps", type=int, choices=range(1, 61), default=60)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--calibrate-eyes", action="store_true")
    p.add_argument("--calibrate-pose-eyes", action="store_true")
    p.add_argument("--left-blink-gain", type=float)
    p.add_argument("--right-blink-gain", type=float)
    p.add_argument("--swap-eyes", action="store_true")
    p.add_argument("--flip-horizontal", action="store_true")
    p.add_argument(
        "--flip-yaw",
        action="store_true",
        help="Invert VTS FaceAngleX only; does not change pose calibration",
    )
    p.add_argument(
        "--link-blinks",
        choices=["off", "right", "left", "either"],
        help="Synchronize eye openness using the selected leader",
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="Synthetic protocol test only; never uses camera",
    )
    p.add_argument(
        "--command", nargs=argparse.REMAINDER, help="SDK sample runner & flags"
    )
    args = p.parse_args()
    for v in (args.left_blink_gain, args.right_blink_gain):
        if v is not None and not 0.5 <= v <= 2.5:
            p.error("blink gain must be in [0.5,2.5]")
    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print("Error:", exc, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    cli()
