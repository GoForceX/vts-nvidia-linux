#!/usr/bin/env python3
"""Win64 portable Python worker: use existing DLC DLLs via documented NvAR 0.8.7 ABI.
Input is tightly packed BGR24 on stdin. Never uses DirectShow/OBS/network."""

import argparse, ctypes as C, json, math, os, sys
from pathlib import Path

U = C.c_uint32
I = C.c_int32
B = C.c_uint8
F = C.c_float
P = C.c_void_p
S = C.c_char_p


class Image(C.Structure):
    _fields_ = [
        ("width", U),
        ("height", U),
        ("pitch", I),
        ("pixelFormat", I),
        ("componentType", I),
        ("pixelBytes", B),
        ("componentBytes", B),
        ("numComponents", B),
        ("planar", B),
        ("gpuMem", B),
        ("colorspace", B),
        ("reserved", B * 2),
        ("pixels", P),
        ("deletePtr", P),
        ("deleteProc", P),
        ("bufferBytes", C.c_uint64),
    ]


class Rect(C.Structure):
    _fields_ = [("x", F), ("y", F), ("width", F), ("height", F)]


class Boxes(C.Structure):
    _fields_ = [("boxes", C.POINTER(Rect)), ("num_boxes", B), ("max_boxes", B)]


class Point(C.Structure):
    _fields_ = [("x", F), ("y", F)]


class Quaternion(C.Structure):
    _fields_ = [("x", F), ("y", F), ("z", F), ("w", F)]


assert (
    C.sizeof(Image) == 64
    and Image.pixels.offset == 32
    and Image.bufferBytes.offset == 56
)
assert (
    C.sizeof(Boxes) == 16 and Boxes.max_boxes.offset == 9 and C.sizeof(Quaternion) == 16
)


def key(group, name):
    return f"NvAR_Parameter_{group}_{name}".encode()


def bind(lib, name, types, restype=I):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = restype
    return fn


def note(*args):
    print(*args, file=sys.stderr, flush=True)


def emit(obj):
    print(
        "MAXINE_FRAME " + json.dumps(obj, allow_nan=False, separators=(",", ":")),
        flush=True,
    )


class Engine:
    def __init__(self, ar, cv, w, h, model=b"models", pose=2, filter=55):
        self.ar = ar
        self.cv = cv
        self.w = w
        self.h = h
        self.handle = P()
        self.stream = P()
        self.gpu = Image()
        self.cpu = Image()
        self.done = False
        self.gpu_allocated = False
        self.buf = (B * (w * h * 3))()
        self.desc = bind(cv, "NvCV_GetErrorStringFromCode", [I], S)
        self.destroy = bind(ar, "NvAR_Destroy", [P])
        self.dealloc = bind(cv, "NvCVImage_Dealloc", [C.POINTER(Image)], None)
        self.stream_destroy = bind(ar, "NvAR_CudaStreamDestroy", [P])
        self.create = bind(ar, "NvAR_Create", [S, C.POINTER(P)])
        self.load = bind(ar, "NvAR_Load", [P])
        self.run = bind(ar, "NvAR_Run", [P])
        self.setstr = bind(ar, "NvAR_SetString", [P, S, S])
        self.setstream = bind(ar, "NvAR_SetCudaStream", [P, S, P])
        self.setu = bind(ar, "NvAR_SetU32", [P, S, U])
        self.getu = bind(ar, "NvAR_GetU32", [P, S, C.POINTER(U)])
        self.setobj = bind(ar, "NvAR_SetObject", [P, S, P, U])
        self.setarray = bind(ar, "NvAR_SetF32Array", [P, S, C.POINTER(F), I])
        self.alloc = bind(
            cv, "NvCVImage_Alloc", [C.POINTER(Image), U, U, I, I, U, U, U]
        )
        self.init = bind(
            cv, "NvCVImage_Init", [C.POINTER(Image), U, U, I, P, I, I, U, U]
        )
        self.transfer = bind(
            cv,
            "NvCVImage_Transfer",
            [C.POINTER(Image), C.POINTER(Image), F, P, C.POINTER(Image)],
        )
        try:
            version = U()
            self.check(
                "NvAR_GetVersion",
                bind(ar, "NvAR_GetVersion", [C.POINTER(U)])(C.byref(version)),
            )
            note("NvAR DLL version:", hex(version.value))
            self.check(
                "NvAR_Create FaceExpressions",
                self.create(b"FaceExpressions", C.byref(self.handle)),
            )
            self.check(
                "NvAR_CudaStreamCreate",
                bind(ar, "NvAR_CudaStreamCreate", [C.POINTER(P)])(C.byref(self.stream)),
            )
            self.check(
                "ModelDir", self.setstr(self.handle, key("Config", "ModelDir"), model)
            )
            self.check(
                "CUDAStream",
                self.setstream(self.handle, key("Config", "CUDAStream"), self.stream),
            )
            self.check(
                "Temporal", self.setu(self.handle, key("Config", "Temporal"), filter)
            )
            self.check(
                "PoseMode", self.setu(self.handle, key("Config", "PoseMode"), pose)
            )
            self.check("NvAR_Load", self.load(self.handle))
            note("NVIDIA model loaded")
            n = U()
            self.check(
                "ExpressionCount",
                self.getu(self.handle, key("Config", "ExpressionCount"), C.byref(n)),
            )
            note("ExpressionCount:", n.value)
            if n.value != 53:
                raise RuntimeError(
                    f"Expected 53 expression coefficients; got {n.value}; aborting safely"
                )
            self.expr = (F * n.value)()
            self.rects = (Rect * 25)()
            self.boxes = Boxes(self.rects, 0, 25)
            self.points = (Point * 126)()
            self.conf = (F * 126)()
            self.pose = Quaternion()
            self.intrinsic = (F * 3)(h, w / 2, h / 2)
            self.check(
                "GPU BGR image", self.alloc(C.byref(self.gpu), w, h, 5, 1, 0, 1, 1)
            )
            self.gpu_allocated = True
            self.check(
                "CPU BGR image",
                self.init(
                    C.byref(self.cpu), w, h, w * 3, C.cast(self.buf, P), 5, 1, 0, 0
                ),
            )
            self.obj("Output", "BoundingBoxes", self.boxes, C.sizeof(Boxes))
            self.obj("Output", "Landmarks", self.points, C.sizeof(Point))
            self.arr("Output", "LandmarksConfidence", self.conf)
            self.arr("Output", "ExpressionCoefficients", self.expr)
            self.obj("Input", "Image", self.gpu, C.sizeof(Image))
            self.arr("Input", "CameraIntrinsicParams", self.intrinsic)
            self.obj("Output", "Pose", self.pose, C.sizeof(Quaternion))
            # Match the official MLP sample (0.8.7) even if not using translation.
            self.translation = (F * 3)()
            self.obj(
                "Output",
                "PoseTranslation",
                self.translation,
                C.sizeof(self.translation),
            )
            note("Inference initialized:", w, h)
        except BaseException:
            self.close()
            raise

    def check(self, stage, code):
        if code:
            msg = self.desc(code)
            raise RuntimeError(
                f"{stage}: {code}: {msg.decode(errors='replace') if msg else 'unknown'}"
            )

    def obj(self, g, name, buf, size):
        self.check(name, self.setobj(self.handle, key(g, name), C.byref(buf), size))

    def arr(self, g, name, buf):
        self.check(name, self.setarray(self.handle, key(g, name), buf, len(buf)))

    def infer(self):
        self.boxes.num_boxes = 0
        self.check(
            "NvCVImage_Transfer",
            self.transfer(C.byref(self.cpu), C.byref(self.gpu), 1.0, self.stream, None),
        )
        ret = self.run(self.handle)
        if ret == -36:
            return {"found": False}
        self.check("NvAR_Run", ret)
        if not 0 < self.boxes.num_boxes <= 25:
            return {"found": False}
        r = max(self.rects[: self.boxes.num_boxes], key=lambda b: b.width * b.height)
        q = [self.pose.x, self.pose.y, self.pose.z, self.pose.w]
        ex = list(self.expr)
        box = [r.x / self.w, r.y / self.h, r.width / self.w, r.height / self.h]
        if (
            not all(map(math.isfinite, q + ex + box))
            or math.hypot(*q) < 0.1
            or min(box[2:]) <= 0
        ):
            return {"found": False}
        return {"found": True, "expr": ex, "q": q, "box": box}

    def close(self):
        if self.done:
            return
        self.done = True
        if self.handle:
            self.destroy(self.handle)
        if self.gpu_allocated:
            self.dealloc(C.byref(self.gpu))
        if self.stream:
            self.stream_destroy(self.stream)


def exact_readinto(src, buf):
    v = memoryview(buf).cast("B")
    at = 0
    while at < len(v):
        n = src.readinto(v[at:])
        if not n:
            if at:
                raise EOFError("partial camera frame")
            return False
        at += n
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--model", default="models")
    p.add_argument("--pose", type=int, default=2)
    p.add_argument("--filter", type=int, default=55)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if os.name != "nt":
        raise RuntimeError("Run this worker inside Wine (Windows Python).")
    if not (1 <= a.width <= 4096 and 1 <= a.height <= 4096):
        raise ValueError("Bad dimensions")
    import msvcrt

    msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
    # cwd is the official VTS MXTracker/v2 folder; no copying of protected DLLs.
    with os.add_dll_directory(str(Path.cwd())):
        cv = C.WinDLL(str(Path("NVCVImage.dll").resolve()))
        ar = C.WinDLL(str(Path("nvARPose.dll").resolve()))
        eng = Engine(ar, cv, a.width, a.height, os.fsencode(a.model), a.pose, a.filter)
        try:
            print("MAXINE_READY", flush=True)
            if a.smoke:
                emit(eng.infer())
                return
            while exact_readinto(sys.stdin.buffer, eng.buf):
                emit(eng.infer())
        finally:
            eng.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        note("WORKER ERROR:", e)
        sys.exit(1)
