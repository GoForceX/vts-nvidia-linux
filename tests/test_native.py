import ctypes as C, io, subprocess, tempfile, unittest, sys
from pathlib import Path
from vts_nvidia_linux.worker import Engine, exact_readinto
from vts_nvidia_linux.native import read_exact

ROOT = Path(__file__).resolve().parents[1]


class Worker(unittest.TestCase):
    def test_abi_and_inference(self):
        with tempfile.TemporaryDirectory() as d:
            so = Path(d) / "mock.so"
            subprocess.run(
                ["cc", "-shared", "-fPIC", str(ROOT / "tests/mock.c"), "-o", str(so)],
                check=True,
            )
            lib = C.CDLL(str(so))
            e = Engine(lib, lib, 64, 48)
            try:
                self.assertEqual(e.infer(), {"found": False})
                e.buf[0] = 255
                f = e.infer()
                self.assertTrue(f["found"])
                self.assertAlmostEqual(f["expr"][10], 0.85)
                self.assertEqual(f["q"], [0, 0, 0, 1])
            finally:
                e.close()

    def test_partial(self):
        b = bytearray(4)
        self.assertTrue(exact_readinto(io.BytesIO(b"abcd"), b))
        self.assertEqual(b, b"abcd")
        self.assertFalse(exact_readinto(io.BytesIO(b""), b))
        with self.assertRaises(EOFError):
            exact_readinto(io.BytesIO(b"a"), b)
        self.assertEqual(read_exact(io.BytesIO(b"abcd"), 4), bytearray(b"abcd"))
        with self.assertRaises(EOFError):
            read_exact(io.BytesIO(b"a"), 4)

    def test_host_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "models").mkdir()
            (d / "nvARPose.dll").touch()
            (d / "NVCVImage.dll").touch()
            (d / "python.exe").touch()
            fake = d / "wine"
            fake.write_text("""#!/usr/bin/env python3
import sys,json
args=sys.argv;n=int(args[args.index('--width')+1])*int(args[args.index('--height')+1])*3
print('MAXINE_READY',flush=True)
while len(sys.stdin.buffer.read(n))==n:
 print('MAXINE_FRAME '+json.dumps({'found':False}),flush=True)
""")
            fake.chmod(0o755)
            r = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "src/vts_nvidia_linux/native.py"),
                    "--dlc",
                    str(d),
                    "--winpython",
                    str(d / "python.exe"),
                    "--wine",
                    str(fake),
                    "--test-pattern",
                    "--width",
                    "64",
                    "--height",
                    "48",
                    "--fps",
                    "10",
                    "--seconds",
                    ".6",
                    "--worker-log",
                    str(d / "worker"),
                    "--capture-log",
                    str(d / "capture"),
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(r.returncode, 0, r.stderr + (d / "capture").read_text())
            self.assertIn("MAXINE_FRAME", r.stdout)
            self.assertIn("inference_frames", r.stderr)


class EyeCalibration(unittest.TestCase):
    def test_swapped_and_cross_talk(self):
        from vts_nvidia_linux.bridge import synthetic_frame
        from vts_nvidia_linux.mapping import (
            eye_calibration,
            calibrated_eye_open,
            Mapper,
        )

        def f(l, r):
            x = synthetic_frame(1)
            x["expr"][10] = l
            x["expr"][11] = r
            return x

        o, l, r, b = f(0.1, 0.12), f(0.18, 0.62), f(0.65, 0.22), f(0.7, 0.72)
        c = eye_calibration([o] * 20, [l] * 20, [r] * 20, [b] * 20)
        self.assertTrue(c["swapped"])
        self.assertEqual(calibrated_eye_open(c, o["expr"]), [1, 1])
        left = calibrated_eye_open(c, l["expr"])
        right = calibrated_eye_open(c, r["expr"])
        self.assertLess(left[0], 0.05)
        self.assertGreater(left[1], 0.95)
        self.assertGreater(right[0], 0.95)
        self.assertLess(right[1], 0.05)
        p = Mapper({"eye_calibration": c}).map(l)
        self.assertLess(p["EyeOpenLeft"], 0.05)
        self.assertGreater(p["EyeOpenRight"], 0.95)
        with self.assertRaises(ValueError):
            eye_calibration([o] * 20, [o] * 20, [o] * 20, [o] * 20)

    def test_explicit_swap(self):
        from vts_nvidia_linux.mapping import Mapper
        from vts_nvidia_linux.bridge import synthetic_frame

        f = synthetic_frame(0)
        f["expr"][10] = 0.85
        f["expr"][11] = 0
        p = Mapper({"swap_eyes": True}).map(f)
        self.assertEqual(p["EyeOpenLeft"], 1)
        self.assertEqual(p["EyeOpenRight"], 0)


class Preprocess(unittest.TestCase):
    def test_profiles(self):
        from vts_nvidia_linux.native import PROFILES, video_filter

        images = {}
        for k in PROFILES:
            p = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=size=96x64:rate=1",
                    "-frames:v",
                    "1",
                    "-vf",
                    video_filter(96, 64, k),
                    "-pix_fmt",
                    "bgr24",
                    "-threads",
                    "1",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ],
                capture_output=True,
                check=True,
                timeout=10,
            )
            self.assertEqual(len(p.stdout), 96 * 64 * 3)
            images[k] = p.stdout
        self.assertTrue(all(images[k] != images["raw"] for k in images if k != "raw"))

    def test_nonlinear_corners(self):
        from vts_nvidia_linux.bridge import synthetic_frame
        from vts_nvidia_linux.mapping import (
            eye_calibration,
            calibrated_eye_open,
            quad_eye_closure,
        )

        o = [0.15, 0.12]
        ds = [[0.55, 0.11], [0.06, 0.65], [0.70, 0.32]]

        def f(x):
            v = synthetic_frame(1)
            v["expr"][10:12] = x
            return v

        p = [o] + [[o[i] + d[i] for i in range(2)] for d in ds]
        c = eye_calibration(*[[f(x)] * 20 for x in p])
        targets = [[1, 1], [0, 1], [1, 0], [0, 0]]
        for x, y in zip(p, targets):
            a = calibrated_eye_open(c, f(x)["expr"])
            for v, w in zip(a, y):
                self.assertAlmostEqual(v, w, places=6)
        # Shared diagonal is continuous; outside calibrated region clamps.
        corners = c["corners"]
        m = [(corners[0][i] + corners[2][i]) / 2 for i in range(2)]
        self.assertTrue(all(abs(v - 0.5) < 1e-8 for v in quad_eye_closure(corners, m)))
        self.assertTrue(all(0 <= v <= 1 for v in quad_eye_closure(corners, [2, -1])))


class PoseAwareEyes(unittest.TestCase):
    def test_pose_neutral_drift_and_dropout(self):
        import math
        from vts_nvidia_linux.bridge import synthetic_frame
        from vts_nvidia_linux.mapping import (
            pose_eye_model,
            pose_eye_open,
            Mapper,
        )

        def f(yaw, l, r):
            f = synthetic_frame(1)
            a = math.radians(yaw / 2)
            f["q"] = [0, math.sin(a), 0, math.cos(a)]
            f["expr"][10:12] = [l, r]
            return f

        o, l, r, b = (
            f(0, 0.05, 0.05),
            f(0, 0.65, 0.15),
            f(0, 0.15, 0.75),
            f(0, 0.85, 0.55),
        )
        left_o = f(-20, 0.35, 0.25)
        left_b = f(-20, 0.82, 0.72)
        right_o = f(20, 0.20, 0.30)
        right_b = f(20, 0.23, 0.83)  # left side occluded
        c, p = pose_eye_model(
            *[[x] * 20 for x in [o, l, r, b, left_o, left_b, right_o, right_b]]
        )
        self.assertEqual(pose_eye_open(p, c, left_o), [1, 1])
        self.assertTrue(all(v < 0.01 for v in pose_eye_open(p, c, left_b)))
        self.assertEqual(pose_eye_open(p, c, right_o), [None, 1])
        self.assertEqual(pose_eye_open(p, c, f(45, 0.8, 0.8)), [None, None])
        mapper = Mapper({"eye_calibration": c, "pose_eye_calibration": p})
        out = mapper.map(right_o)
        self.assertNotIn("EyeOpenLeft", out)
        self.assertIn("EyeOpenRight", out)
        self.assertIn("FaceAngleX", out)
        linked = Mapper(
            {"eye_calibration": c, "pose_eye_calibration": p, "blink_link": "left"}
        )
        both = linked.map(right_o)
        self.assertEqual((both["EyeOpenLeft"], both["EyeOpenRight"]), (1, 1))
        both = linked.map(f(45, 0.8, 0.8))
        self.assertNotIn("EyeOpenLeft", both)
        self.assertNotIn("EyeOpenRight", both)

    def test_independent_gain(self):
        from vts_nvidia_linux.mapping import Mapper
        from vts_nvidia_linux.bridge import synthetic_frame

        f = synthetic_frame(1)
        f["expr"][10:12] = [0.425, 0.425]
        p = Mapper({"blink_gain": [1.5, 1]}).map(f)
        self.assertAlmostEqual(p["EyeOpenLeft"], 0.25)
        self.assertAlmostEqual(p["EyeOpenRight"], 0.5)


class LinkedEyes(unittest.TestCase):
    def test_link_leader(self):
        from vts_nvidia_linux.mapping import Mapper
        from vts_nvidia_linux.bridge import synthetic_frame

        f = synthetic_frame(1)
        f["expr"][10:12] = [0.85, 0]
        p = Mapper({"blink_link": "right", "blink_gain": [1.5, 1]}).map(f)
        self.assertEqual((p["EyeOpenLeft"], p["EyeOpenRight"]), (1, 1))
        p = Mapper({"blink_link": "either"}).map(f)
        self.assertEqual((p["EyeOpenLeft"], p["EyeOpenRight"]), (0, 0))
        f["expr"][10:12] = [0, 0.85]
        p = Mapper({"blink_link": "right"}).map(f)
        self.assertEqual((p["EyeOpenLeft"], p["EyeOpenRight"]), (0, 0))

    def test_yaw_only(self):
        import math
        from vts_nvidia_linux.mapping import Mapper
        from vts_nvidia_linux.bridge import synthetic_frame

        f = synthetic_frame(1)
        a = math.radians(10)
        f["q"] = [0, math.sin(a), 0, math.cos(a)]
        p = Mapper(
            {"calibration": {"neutral_q": [0, 0, 0, 1]}, "signs": {"FaceAngleX": -1}}
        ).map(f)
        self.assertAlmostEqual(p["FaceAngleX"], -20)
        self.assertAlmostEqual(p["FaceAngleY"], 0)
