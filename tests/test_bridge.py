import asyncio, copy, json, math, tempfile, unittest
from pathlib import Path
import websockets
from vts_nvidia_linux.bridge import Source, drive, synthetic_frame
from vts_nvidia_linux.mapping import (
    Mapper,
    calibration,
    valid,
    angles,
    custom_name,
    NAMES,
)


class Mapping(unittest.TestCase):
    def frame(self):
        return {
            "found": True,
            "q": [0, 0, 0, 1],
            "box": [0.3, 0.2, 0.4, 0.5],
            "expr": [0.0] * 53,
        }

    def test_blink_independent(self):
        f = self.frame()
        m = Mapper()
        f["expr"][10] = 0.85
        p = m.map(f)
        self.assertEqual(p["EyeOpenLeft"], 0)
        self.assertEqual(p["EyeOpenRight"], 1)

    def test_calibration(self):
        a = self.frame()
        b = copy.deepcopy(a)
        c = copy.deepcopy(a)
        a["expr"][10:12] = [0.23, 0.31]
        b["expr"][10:12] = [0.72, 0.77]
        c["expr"][26] = 0.7
        cfg = calibration([a] * 10, [b] * 10, [c] * 10)
        m = Mapper({"calibration": cfg})
        self.assertEqual(m.map(a)["EyeOpenLeft"], 1)
        self.assertEqual(m.map(b)["EyeOpenLeft"], 0)
        self.assertEqual(m.map(b)["EyeOpenRight"], 0)
        with self.assertRaises(ValueError):
            calibration([a] * 10, [a] * 10, [c] * 10)

    def test_pose(self):
        a = math.radians(20)
        self.assertAlmostEqual(angles([0, math.sin(a / 2), 0, math.cos(a / 2)])[0], 20)
        self.assertAlmostEqual(
            angles(
                [0, math.sin(a / 2), 0, math.cos(a / 2)],
                [0, math.sin(a / 2), 0, math.cos(a / 2)],
            )[0],
            0,
        )

    def test_invalid_and_custom(self):
        m = Mapper({"custom_blendshapes": True})
        f = self.frame()
        p = m.map(f)
        self.assertEqual(len([k for k in p if k.startswith("Maxine")]), 53)
        self.assertEqual(len(set(custom_name(n) for n in NAMES)), 53)
        self.assertTrue(
            all(custom_name(n).isalnum() and len(custom_name(n)) <= 32 for n in NAMES)
        )
        f["expr"][10] = float("nan")
        self.assertFalse(valid(f))
        self.assertEqual(m.map(f), {})


class Integration(unittest.IsolatedAsyncioTestCase):
    async def test_real_websocket_and_stale_release(self):
        received = []
        calls = []

        async def server(ws):
            async for msg in ws:
                req = json.loads(msg)
                kind = req["messageType"]
                calls.append(kind)
                data = {
                    "AuthenticationTokenRequest": {"authenticationToken": "dummy"},
                    "AuthenticationRequest": {"authenticated": True},
                    "InputParameterListRequest": {
                        "defaultParameters": [
                            {"name": "EyeOpenLeft", "min": 0, "max": 1},
                            {"name": "FaceAngleX", "min": -30, "max": 30},
                        ],
                        "customParameters": [],
                    },
                }.get(kind, {})
                if kind == "InjectParameterDataRequest":
                    self.assertTrue(
                        req["data"]["parameterValues"],
                        "VTS rejects empty injection (450)",
                    )
                    received.append(req["data"])
                await ws.send(
                    json.dumps(
                        {
                            "requestID": req["requestID"],
                            "messageType": kind.replace("Request", "Response"),
                            "data": data,
                        }
                    )
                )

        async with websockets.serve(server, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            with tempfile.TemporaryDirectory() as d:
                src = Source()
                src.latest = synthetic_frame(1)
                src.stamp = asyncio.get_running_loop().time()
                src.seq = 1
                worker = asyncio.create_task(
                    drive(
                        src, Mapper(), f"ws://127.0.0.1:{port}", Path(d) / "token", 30
                    )
                )
                await asyncio.sleep(0.18)
                self.assertTrue(
                    any(r["faceFound"] and r["parameterValues"] for r in received)
                )
                await asyncio.sleep(0.3)
                stale_count = len(received)
                await asyncio.sleep(0.15)
                self.assertEqual(len(received), stale_count)
                self.assertTrue(all(r["parameterValues"] for r in received))
                src.latest = synthetic_frame(2)
                src.stamp = asyncio.get_running_loop().time()
                src.seq += 1
                await asyncio.sleep(0.15)
                self.assertGreater(len(received), stale_count)
                src.done = True
                await asyncio.wait_for(worker, 2)
                self.assertEqual((Path(d) / "token").read_text(), "dummy")
                self.assertEqual((Path(d) / "token").stat().st_mode & 0o777, 0o600)
                self.assertIn("AuthenticationTokenRequest", calls)
                self.assertIn("InputParameterListRequest", calls)

    async def test_source_drain(self):
        reader = asyncio.StreamReader()
        src = Source()
        f = synthetic_frame(1)
        reader.feed_data(("log\nMAXINE_FRAME " + json.dumps(f) + "\n").encode())
        reader.feed_eof()
        await src.drain(reader)
        self.assertTrue(src.done)
        self.assertEqual(src.seq, 1)
        self.assertTrue(valid(src.latest))


if __name__ == "__main__":
    unittest.main()
