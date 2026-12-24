"""Pure facial expression and calibration mapping; no I/O."""

import json
import math
import statistics
import time

NAMES = """browDown_L browDown_R browInnerUp_L browInnerUp_R browOuterUp_L browOuterUp_R cheekPuff_L cheekPuff_R cheekSquint_L cheekSquint_R eyeBlink_L eyeBlink_R eyeLookDown_L eyeLookDown_R eyeLookIn_L eyeLookIn_R eyeLookOut_L eyeLookOut_R eyeLookUp_L eyeLookUp_R eyeSquint_L eyeSquint_R eyeWide_L eyeWide_R jawForward jawLeft jawOpen jawRight mouthClose mouthDimple_L mouthDimple_R mouthFrown_L mouthFrown_R mouthFunnel mouthLeft mouthLowerDown_L mouthLowerDown_R mouthPress_L mouthPress_R mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmile_L mouthSmile_R mouthStretch_L mouthStretch_R mouthUpperUp_L mouthUpperUp_R noseSneer_L noseSneer_R""".split()


def custom_name(name):
    return "Maxine" + name.replace("_", "")


def clamp(x, lo=0.0, hi=1.0):
    return min(hi, max(lo, x))


def finite_vec(v, n):
    return (
        isinstance(v, list)
        and len(v) == n
        and all(type(x) in (float, int) and math.isfinite(x) for x in v)
    )


def valid(frame):
    return (
        isinstance(frame, dict)
        and frame.get("found") is True
        and finite_vec(frame.get("q"), 4)
        and math.hypot(*frame["q"]) > 0.1
        and finite_vec(frame.get("expr"), 53)
        and finite_vec(frame.get("box"), 4)
        and min(frame["box"][2:]) > 0
    )


def normalized(q):
    n = math.hypot(*q)
    return [x / n for x in q]


def quat_mul(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return [
        w * X + x * W + y * Z - z * Y,
        w * Y - x * Z + y * W + z * X,
        w * Z + x * Y - y * X + z * W,
        w * W - x * X - y * Y - z * Z,
    ]


def angles(q, neutral=None):
    q = normalized(q)
    if neutral:
        x, y, z, w = normalized(neutral)
        q = normalized(quat_mul([-x, -y, -z, w], q))
    x, y, z, w = q
    # Intrinsic XYZ-equivalent roll/pitch/yaw decomposition; verify directions in VTS.
    pitch = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    yaw = math.asin(clamp(2 * (w * y - z * x), -1, 1))
    roll = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return [math.degrees(a) for a in [yaw, pitch, roll]]


def box_center(b):
    return [b[0] + b[2] / 2, b[1] + b[3] / 2, b[3]]


def median_col(frames, key):
    return [statistics.median(v) for v in zip(*(f[key] for f in frames))]


def calibration(open_frames, closed_frames, mouth_frames):
    if min(len(open_frames), len(closed_frames), len(mouth_frames)) < 10:
        raise ValueError("Need at least 10 valid frames per stage")
    e = median_col(open_frames, "expr")
    c = median_col(closed_frames, "expr")
    m = median_col(mouth_frames, "expr")
    if min(c[10] - e[10], c[11] - e[11]) < 0.08:
        raise ValueError(
            "Blink signal separation < 0.08; glasses/reflection may obscure eyes. Retry or change lighting."
        )
    if m[26] - e[26] < 0.08:
        raise ValueError("Mouth calibration range too small.")
    q0 = normalized(open_frames[0]["q"])
    qs = [normalized(f["q"]) for f in open_frames]
    qs = [
        [v * (-1 if sum(a * b for a, b in zip(q, q0)) < 0 else 1) for v in q]
        for q in qs
    ]
    return {
        "neutral_expr": e,
        "closed_blink": [c[10], c[11]],
        "mouth_open": m[26],
        "neutral_q": normalized([statistics.median(x) for x in zip(*qs)]),
        "neutral_box": median_col(open_frames, "box"),
    }


def eye_calibration(open_frames, left_frames, right_frames, both_frames):
    """Estimate two independent blink responses, allowing an unknown L/R convention."""
    stages = [open_frames, left_frames, right_frames, both_frames]
    if min(map(len, stages)) < 10:
        raise ValueError("Each eye stage needs >=10 valid frames.")

    def blink_vec(rows):
        return [statistics.median(f["expr"][i] for f in rows) for i in (10, 11)]

    o, l, r, b = map(blink_vec, stages)
    ld = [l[i] - o[i] for i in range(2)]
    rd = [r[i] - o[i] for i in range(2)]
    swapped = ld[1] + rd[0] > ld[0] + rd[1]
    i, j = (1, 0) if swapped else (0, 1)

    # Use absolute noise and left/right separation gates; refuse to amplify noise.
    def spread(rows, k):
        xs = sorted(f["expr"][10 + k] for f in rows)
        return xs[int(0.9 * (len(xs) - 1))] - xs[int(0.1 * (len(xs) - 1))]

    summary = {
        "open": o,
        "left_wink_delta": ld,
        "right_wink_delta": rd,
        "both_delta": [b[k] - o[k] for k in range(2)],
        "swapped": swapped,
    }
    print("Eye diagnostics:", json.dumps(summary), flush=True)
    if (
        ld[i] < max(0.05, 2.5 * spread(open_frames, i))
        or rd[j] < max(0.05, 2.5 * spread(open_frames, j))
        or ld[i] - ld[j] < 0.025
        or rd[j] - rd[i] < 0.025
    ):
        raise ValueError(
            "Blink signal or left/right separation insufficient; calibration not saved. Try different lighting or --filter 311."
        )
    corners = [o, l, b, r]  # 00,10,11,01, anatomical labels
    # Convex, nondegenerate quadrilateral: each action must remain identifiable.
    validate_eye_corners(corners)
    cal = {
        "corners": corners,
        "deadzone": [0.02, 0.02],
        "swapped": swapped,
        "method": "quad-v1",
    }
    noise = []
    for side in range(2):
        vals = sorted(
            quad_eye_closure(corners, [f["expr"][10], f["expr"][11]])[side]
            for f in open_frames
        )
        noise.append(min(0.20, max(0.02, vals[int(0.9 * (len(vals) - 1))])))
    cal["deadzone"] = noise
    return cal


EYE_TARGETS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def cross2(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def validate_eye_corners(corners):
    if (
        not isinstance(corners, list)
        or len(corners) != 4
        or not all(finite_vec(p, 2) for p in corners)
    ):
        raise ValueError("Invalid eye calibration corners")
    areas = [
        cross2(corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4]) for i in range(4)
    ]
    if min(map(abs, areas)) < 0.012 or not (
        all(a > 0 for a in areas) or all(a < 0 for a in areas)
    ):
        raise ValueError(
            "Four eye states overlap or are too close; calibration not saved. Improve visibility or repeat."
        )


def quad_eye_closure(corners, point):
    # Two affine triangles, continuous along their shared diagonal.
    for idx in ((0, 1, 2), (0, 2, 3)):
        a, b, c = [corners[i] for i in idx]
        den = cross2(a, b, c)
        if abs(den) < 1e-10:
            continue
        wa = cross2(point, b, c) / den
        wb = cross2(a, point, c) / den
        wc = 1 - wa - wb
        if min(wa, wb, wc) >= -1e-7:
            return [
                clamp(sum(w * EYE_TARGETS[i][side] for w, i in zip((wa, wb, wc), idx)))
                for side in (0, 1)
            ]
    # Outside observed domain: nearest boundary, no extrapolation.
    best = None
    for i in range(4):
        j = (i + 1) % 4
        a, b = corners[i], corners[j]
        u = [b[k] - a[k] for k in range(2)]
        t = clamp(
            sum((point[k] - a[k]) * u[k] for k in range(2))
            / max(1e-12, sum(v * v for v in u))
        )
        dist = sum((point[k] - a[k] - t * u[k]) ** 2 for k in range(2))
        if best is None or dist < best[0]:
            best = (
                dist,
                [
                    (1 - t) * EYE_TARGETS[i][side] + t * EYE_TARGETS[j][side]
                    for side in (0, 1)
                ],
            )
    return best[1]


def calibrated_eye_open(cal, expr):
    if "corners" in cal:
        z = quad_eye_closure(cal["corners"], [expr[10], expr[11]])
        return [
            1 - clamp((v - d) / max(0.12, 1 - d))
            for v, d in zip(z, cal.get("deadzone", [0.02, 0.02]))
        ]
    # Backward compatibility with v0.2.2 linear calibrations.
    x = [expr[10] - cal["open"][0], expr[11] - cal["open"][1]]
    z = [sum(a * b for a, b in zip(row, x)) for row in cal["inverse"]]
    return [
        1 - clamp((v - d) / max(0.12, h - d))
        for v, d, h in zip(z, cal["deadzone"], cal["closed"])
    ]


def median_quat(frames):
    q0 = normalized(frames[0]["q"])
    qs = [normalized(f["q"]) for f in frames]
    qs = [
        [x * (-1 if sum(a * b for a, b in zip(q, q0)) < 0 else 1) for x in q]
        for q in qs
    ]
    return normalized([statistics.median(col) for col in zip(*qs)])


def pose_anchor(open_frames, closed_frames, neutral_q):
    if min(len(open_frames), len(closed_frames)) < 10:
        raise ValueError("Not enough valid frames at this angle")

    def yawstats(rows):
        vals = sorted(angles(f["q"], neutral_q)[0] for f in rows)
        return statistics.median(vals), vals[int(0.9 * (len(vals) - 1))] - vals[
            int(0.1 * (len(vals) - 1))
        ]

    oy, oj = yawstats(open_frames)
    cy, cj = yawstats(closed_frames)
    if max(oj, cj) > 9 or abs(oy - cy) > 8:
        raise ValueError(
            "Head moved too much between open/closed; please hold the same angle"
        )
    o = median_col(open_frames, "expr")[10:12]
    b = median_col(closed_frames, "expr")[10:12]
    noise = []
    for k in (10, 11):
        vals = sorted(f["expr"][k] for f in open_frames)
        noise.append(
            vals[int(0.9 * (len(vals) - 1))] - vals[int(0.1 * (len(vals) - 1))]
        )
    return {"yaw": (oy + cy) / 2, "open": o, "both": b, "noise": noise}


def pose_eye_model(
    front_open, left, right, front_both, side1_open, side1_both, side2_open, side2_both
):
    base = eye_calibration(front_open, left, right, front_both)
    q = median_quat(front_open)
    anchors = [
        pose_anchor(*pair, q)
        for pair in [
            (front_open, front_both),
            (side1_open, side1_both),
            (side2_open, side2_both),
        ]
    ]
    f = anchors[0]
    if abs(f["yaw"]) > 6:
        raise ValueError("Frontal calibration not stable")
    f["yaw"] = 0.0
    anchors.sort(key=lambda a: a["yaw"])
    if not (-45 <= anchors[0]["yaw"] <= -10 and 10 <= anchors[-1]["yaw"] <= 45):
        raise ValueError(
            "Need opposite head turns of 10–45 degrees; try around 20° each"
        )
    print("Pose eye anchors:", json.dumps(anchors), flush=True)
    return base, {"neutral_q": q, "anchors": anchors, "max_extrapolation": 8.0}


def pose_eye_open(posecal, eyecal, frame):
    yaw = angles(frame["q"], posecal["neutral_q"])[0]
    anchors = posecal["anchors"]
    if yaw < anchors[0]["yaw"] - posecal.get("max_extrapolation", 8) or yaw > anchors[
        -1
    ]["yaw"] + posecal.get("max_extrapolation", 8):
        return [None, None]
    yaw = clamp(yaw, anchors[0]["yaw"], anchors[-1]["yaw"])
    lo, hi = anchors[0], anchors[1]
    if yaw >= anchors[1]["yaw"]:
        lo, hi = anchors[1], anchors[2]
    t = (yaw - lo["yaw"]) / max(0.001, hi["yaw"] - lo["yaw"])
    lerp = lambda k: [(1 - t) * a + t * b for a, b in zip(lo[k], hi[k])]
    o, b, noise = lerp("open"), lerp("both"), lerp("noise")
    f0, f1 = eyecal["corners"][0], eyecal["corners"][2]
    spans = [b[i] - o[i] for i in range(2)]
    ref = [f1[i] - f0[i] for i in range(2)]
    good = [
        spans[i] >= max(0.055, 0.25 * ref[i], 2.5 * noise[i]) and ref[i] > 0.04
        for i in range(2)
    ]
    if all(good):
        ex = frame["expr"][:]
        # Normalize pose-induced changes in both baseline and observed closure amplitude.
        ex[10:12] = [f0[i] + (ex[10 + i] - o[i]) * ref[i] / spans[i] for i in range(2)]
        return calibrated_eye_open(eyecal, ex)
    # A poorly visible eye must not create false closure or force the other eye.
    raw_op = [
        1 - clamp((frame["expr"][10 + i] - o[i]) / spans[i]) if good[i] else None
        for i in range(2)
    ]
    return raw_op[::-1] if eyecal.get("swapped") else raw_op


class Mapper:
    def __init__(self, cfg=None):
        cfg = cfg or {}
        self.cal = cfg.get("calibration", {})
        self.sign = cfg.get("signs", {})
        self.gain = cfg.get("gains", {})
        self.tau = cfg.get("smoothing_ms", {})
        self.previous = {}
        self.last = None
        self.auto_q = None
        self.auto_box = None
        self.enabled = cfg.get("parameters", None)
        self.custom = cfg.get("custom_blendshapes", False)
        self.eye_cal = cfg.get("eye_calibration")
        if self.eye_cal and "corners" in self.eye_cal:
            validate_eye_corners(self.eye_cal["corners"])
        self.swap_eyes = cfg.get("swap_eyes", False)
        self.flip_horizontal = cfg.get("flip_horizontal", False)
        self.pose_eye_cal = cfg.get("pose_eye_calibration")
        self.blink_gain = cfg.get("blink_gain", [1.0, 1.0])
        self.blink_link = cfg.get("blink_link", "off")

    def reset(self):
        self.previous = {}
        self.last = None

    def map(self, f, now=None):
        if not valid(f):
            self.reset()
            return {}
        now = time.monotonic() if now is None else now
        raw = dict(zip(NAMES, map(clamp, f["expr"])))
        neutral = dict(zip(NAMES, self.cal.get("neutral_expr", [0.0] * 53)))

        def e(k):
            return clamp((raw[k] - neutral[k]) / max(0.1, 1 - neutral[k]))

        def blink(i, side):
            low = neutral["eyeBlink_" + side]
            high = self.cal.get("closed_blink", [0.85, 0.85])[i]
            return 1 - clamp((raw["eyeBlink_" + side] - low) / max(0.08, high - low))

        if self.auto_q is None:
            self.auto_q = f["q"]
            self.auto_box = f["box"]
        yaw, pitch, roll = angles(f["q"], self.cal.get("neutral_q", self.auto_q))
        bx, by, bh = box_center(f["box"])
        nx, ny, nh = box_center(self.cal.get("neutral_box", self.auto_box))
        jaw0 = neutral["jawOpen"]
        jawhi = self.cal.get("mouth_open", 0.8)
        mouth = clamp(
            (
                (raw["jawOpen"] - jaw0)
                - max(0.0, raw["mouthClose"] - neutral["mouthClose"])
            )
            / max(0.08, jawhi - jaw0)
        )
        brow_l = clamp(
            0.5
            + 0.5 * max(e("browInnerUp_L"), e("browOuterUp_L"))
            - 0.5 * e("browDown_L")
        )
        brow_r = clamp(
            0.5
            + 0.5 * max(e("browInnerUp_R"), e("browOuterUp_R"))
            - 0.5 * e("browDown_R")
        )
        p = {
            "FaceAngleX": yaw,
            "FaceAngleY": pitch,
            "FaceAngleZ": roll,
            "FacePositionX": clamp((bx - nx) * 10, -10, 10),
            "FacePositionY": clamp((ny - by) * 10, -10, 10),
            "FacePositionZ": clamp(
                5 * math.log(max(bh, 1e-5) / max(nh, 1e-5)), -10, 10
            ),
            "EyeOpenLeft": blink(0, "L"),
            "EyeOpenRight": blink(1, "R"),
            "EyeLeftX": e("eyeLookOut_L") - e("eyeLookIn_L"),
            "EyeRightX": e("eyeLookIn_R") - e("eyeLookOut_R"),
            "EyeLeftY": e("eyeLookUp_L") - e("eyeLookDown_L"),
            "EyeRightY": e("eyeLookUp_R") - e("eyeLookDown_R"),
            "MouthOpen": mouth,
            "MouthSmile": clamp(
                0.5
                + 0.5
                * (
                    e("mouthSmile_L")
                    + e("mouthSmile_R")
                    - e("mouthFrown_L")
                    - e("mouthFrown_R")
                )
                / 2
            ),
            "MouthX": e("mouthRight") - e("mouthLeft"),
            "BrowLeftY": brow_l,
            "BrowRightY": brow_r,
            "Brows": (brow_l + brow_r) / 2,
        }
        if self.eye_cal:
            eye = (
                pose_eye_open(self.pose_eye_cal, self.eye_cal, f)
                if self.pose_eye_cal and "corners" in self.eye_cal
                else calibrated_eye_open(self.eye_cal, f["expr"])
            )
            p["EyeOpenLeft"], p["EyeOpenRight"] = eye
        if self.swap_eyes:
            for L, R in [
                ("EyeOpenLeft", "EyeOpenRight"),
                ("EyeLeftX", "EyeRightX"),
                ("EyeLeftY", "EyeRightY"),
                ("BrowLeftY", "BrowRightY"),
            ]:
                p[L], p[R] = p[R], p[L]
        for i, k in enumerate(("EyeOpenLeft", "EyeOpenRight")):
            if p[k] is not None:
                p[k] = 1 - clamp((1 - p[k]) * self.blink_gain[i])
        if self.flip_horizontal:
            for k in (
                "FaceAngleX",
                "FaceAngleZ",
                "FacePositionX",
                "EyeLeftX",
                "EyeRightX",
                "MouthX",
            ):
                p[k] = -p[k]
        if self.custom:
            p.update({custom_name(name): e(name) for name in NAMES})
        dt = (now - self.last) if self.last is not None else 1.0
        if dt > 0.3:
            self.previous = {}
        self.last = now
        out = {}
        for k, v in p.items():
            if v is None:
                continue
            if (
                self.enabled is not None
                and not k.startswith("Maxine")
                and k not in self.enabled
            ):
                continue
            if k.startswith("FaceAngle"):
                v = clamp(v, -90.0, 90.0)
            # sign/gain around midpoint for brow/smile/open channels, around 0 for others
            mid = (
                0.5 if k in {"BrowLeftY", "BrowRightY", "Brows", "MouthSmile"} else 0.0
            )
            v = mid + (v - mid) * self.sign.get(k, 1) * self.gain.get(k, 1)
            tau = self.tau.get(k, 0 if k.startswith("EyeOpen") else 40) / 1000.0
            alpha = 1.0 if tau <= 0 else 1 - math.exp(-max(dt, 0) / tau)
            out[k] = self.previous.get(k, v) + alpha * (v - self.previous.get(k, v))
        if self.blink_link != "off":
            keys = ("EyeOpenLeft", "EyeOpenRight")
            available = [out[k] for k in keys if k in out]
            if available:
                if self.blink_link == "right":
                    linked = out.get(keys[1], available[0])
                elif self.blink_link == "left":
                    linked = out.get(keys[0], available[-1])
                else:
                    linked = min(available)
                for k in keys:
                    if self.enabled is None or k in self.enabled:
                        out[k] = clamp(linked)
        self.previous = out
        return out
