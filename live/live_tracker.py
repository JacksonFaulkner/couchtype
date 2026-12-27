"""Causal two-hand tracker for live use: LiveTracker().step(bgr, t_ms) -> (xy[2,21,2], conf[2,21]) or None.

Hand 0 is the typist's LEFT hand (image RIGHT), as in modules/landmarks.py. MediaPipe finds the hands in a
background thread; after that each crop comes from the previous joints, so step() never waits for a search.
"""
import os
import subprocess
import threading
import hashlib
import io
import warnings
import zipfile
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CACHE = Path(os.environ.get("COUCH_MODELS", Path.home() / ".cache" / "couch_typing"))
MODELS = {  # same files and hashes as modules/landmarks.py
    "rtm": ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
            "rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip",
            "45c9e1aa21b8fe33859973c49bce4647645d312e7a226e398a42f9137d44a56d", "end2end.onnx"),
    "distill": ("https://huggingface.co/tasmulaev/rtmpose-m-distill/resolve/main/onnx/"
                "rtmpose-m-distill-256x256.onnx", "6d50664e566fffee41a090c98f75e893b50846a753b802dbf5e2072a8dfd7784", None),
    "mediapipe": ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
                  "float16/1/hand_landmarker.task", "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1", None),
}
cv2.setNumThreads(1)
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def model_path(name):
    url, sha, member = MODELS[name]
    path = CACHE / f"{name}{'.onnx' if member else Path(url).suffix}"
    if not path.exists():
        print(f"first start: downloading the hand tracker ({name})", flush=True)
        data = subprocess.run(["curl", "-fsSL", "--max-time", "600", url], check=True, capture_output=True).stdout  # python.org's Python has no root certificates
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError(f"unexpected contents for {url}")
        if member:
            z = zipfile.ZipFile(io.BytesIO(data))
            data = z.read(next(n for n in z.namelist() if n.endswith(member)))
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return str(path)


def fast_path(name, batch):
    """Fixed-batch half-precision copy of a model (3x faster on the Neural Engine), built once with the onnx package."""
    path = CACHE / f"{name}_b{batch}_fp16.onnx"
    if not path.exists():
        import onnx
        from onnxconverter_common import float16
        o = ort.SessionOptions()
        o.log_severity_level = 3
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        o.add_free_dimension_override_by_name("batch", batch)
        tmp = CACHE / f"{name}_b{batch}.{os.getpid()}.tmp"
        o.optimized_model_filepath = str(tmp)
        ort.InferenceSession(model_path(name), o, providers=["CPUExecutionProvider"])
        m = onnx.load(str(tmp))
        for v in (*m.graph.input, *m.graph.output):
            d = v.type.tensor_type.shape.dim[0]
            d.Clear()
            d.dim_value = batch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = float16.convert_float_to_float16(onnx.shape_inference.infer_shapes(m), keep_io_types=True)
        onnx.save(m, str(tmp))
        tmp.replace(path)
    return str(path)


def session(name, batch, units="CPUAndNeuralEngine", fp16=True):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    path = model_path(name)
    if fp16 and units != "CPU":
        try:
            path = fast_path(name, batch)
        except ImportError:
            print("live_tracker: add --with onnx --with onnxconverter-common for a 3x faster model")
    if path == model_path(name):
        opts.add_free_dimension_override_by_name("batch", batch)
    cpu = ["CPUExecutionProvider"]
    if units != "CPU":
        try:
            return ort.InferenceSession(path, opts, providers=[
                ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": units})] + cpu)
        except Exception as e:
            print("live_tracker: CoreML unavailable, using the CPU:", e)
    return ort.InferenceSession(path, opts, providers=cpu)


def decode(s):
    """Sub-pixel peak position (crop px) and height of SimCC scores[..., 512]."""
    k = np.clip(s.argmax(-1)[..., None] + np.arange(-6, 7), 0, s.shape[-1] - 1)
    w = np.clip(np.take_along_axis(s, k, -1), 0, None) ** 2 + 1e-12
    return (w * k).sum(-1) / w.sum(-1) / 2, s.max(-1)


MIRROR = np.array([0, 17, 18, 19, 20, 13, 14, 15, 16, 9, 10, 11, 12, 5, 6, 7, 8, 1, 2, 3, 4])


def unflip(P):
    """Undo mirrored hands. P[..., 2 hands, 21, 3]; returns the corrected copy and which hands [..., 2] were flipped.

    The models sometimes read a hand as the other-sided one: thumb and little finger trade places, and so do index
    and ring. Which hand is which is known from the image side, so the finger order across the image settles it.
    """
    x = P[..., 1:, 0].reshape(*P.shape[:-2], 5, 4).mean(-1) @ np.arange(-2.0, 3.0)  # hand 0 runs thumb to little finger
    bad = x * np.array([1, -1]) < 0
    return np.where(bad[..., None, None], P[..., MIRROR, :], P), bad


def seam(img, xl, xr, y0, y1, mid, width, shrink=4):
    """landmarks.seam on a shrunken strip: x of the cheapest top-to-bottom line between the hands, per image row."""
    H, W = img.shape[:2]
    xl, xr, y0, y1 = int(max(xl, 0)), int(min(xr, W)), int(max(y0, 0)), int(min(y1, H))
    if xr - xl < 6 * shrink or y1 - y0 < 6 * shrink:
        return None
    nx, ny = (xr - xl) // shrink, (y1 - y0) // shrink
    lab = cv2.cvtColor(cv2.resize(img[y0:y1, xl:xr], (nx, ny), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    red, light = lab[..., 1] - 128, lab[..., 0]
    crease = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((1, max(3, 15 // shrink | 1)), np.uint8))
    skin = np.clip((red - 8) / 12, 0, 1) * np.clip(1 - crease / 25, 0.1, 1)
    x = np.arange(nx)
    px = xl + (x + .5) * (xr - xl) / nx
    cost = skin + 0.02 + 0.15 * np.minimum(((px - mid) / width) ** 2, 4)
    acc, back = cost.copy(), np.zeros(cost.shape, int)
    pad = np.full(nx + 2, 1e9, np.float32)
    for r in range(1, ny):
        pad[1:-1] = acc[r - 1]
        opts = np.stack([pad[1:-1], pad[:-2] + 0.1, pad[2:] + 0.1])
        k = opts.argmin(0)
        back[r] = x + np.array([0, -1, 1])[k]
        acc[r] += opts.min(0)
    path = np.empty(ny, int)
    path[-1] = acc[-1].argmin()
    for r in range(ny - 1, 0, -1):
        path[r - 1] = back[r][path[r]]
    return np.interp(np.arange(H), y0 + (np.arange(ny) + .5) * (y1 - y0) / ny, px[path]).astype(np.float32)


class LiveTracker:
    """models: 'rtm' and/or 'distill'; views: (crop scale, rotation in degrees) per hand, batched together.

    cut: 'seam' (small version of the offline seam path) or 'straight' (vertical line between the hands).
    background=False makes the searches block, for repeatable replays.
    """

    def __init__(self, models=("rtm",), views=((1.3, 0),), units="CPUAndNeuralEngine", cut="seam", background=True,
                 recheck_ms=3000, fp16=True):
        self.views, self.cut, self.background, self.recheck_ms = tuple(views), cut, background, recheck_ms
        self.sess = [session(m, 2 * len(self.views), units, fp16) for m in models]
        blank = np.zeros((2 * len(self.views), 3, 256, 256), np.float32)
        for _ in range(3):  # compile and warm up here, not on the first frame
            for m in self.sess:
                m.run(None, {"input": blank})
        self.X = blank
        self.det = None
        self._load()
        self.lock, self.wake, self.job, self.gen = threading.Lock(), threading.Event(), None, 0
        self.error = None
        self.reset()
        if background:
            threading.Thread(target=self._worker, daemon=True).start()

    def reset(self):
        """Forget the hands (new camera session). Searches still running are discarded."""
        with self.lock:
            self.gen += 1
            self.job, self.found, self.busy = None, None, False
            self.centre = self.size = self.prev = self.inner = self.mid = None
            self.sizes, self.bad, self.asked = [], 0, -1e9

    # ---- search -------------------------------------------------------------------------------
    def _load(self):
        if self.det is None:
            import mediapipe as mp
            v = mp.tasks.vision
            self.det = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=model_path("mediapipe")), num_hands=2,
                min_hand_detection_confidence=0.2, min_hand_presence_confidence=0.2))

    def _detect(self, img):
        import mediapipe as mp
        self._load()
        H, W = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        hs = sorted((np.array([[p.x * W, p.y * H] for p in h]) for h in res.hand_landmarks), key=lambda q: -q[:, 0].mean())
        if len(hs) != 2 or hs[0][:, 0].mean() - hs[1][:, 0].mean() < 0.1 * W:
            return None
        lo, hi = np.array([q.min(0) for q in hs]), np.array([q.max(0) for q in hs])
        inner = np.array([hs[0][[6, 18], 0].min(), hs[1][[6, 18], 0].max()])
        return (lo + hi) / 2, (hi - lo).max(1) * 1.1, inner

    def _worker(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            with self.lock:
                job, self.job = self.job, None
            if job is None:
                continue
            try:
                out = self._detect(job[1])
            except Exception as e:  # keep the live loop alive; the app can show self.error
                self.error, out = e, None
            with self.lock:
                if job[0] == self.gen:
                    self.found, self.busy = out, False

    def _ask(self, img, t_ms):
        self.asked = t_ms
        if not self.background:
            self.found = self._detect(img)
            return
        with self.lock:
            if not self.busy:
                self.busy, self.job = True, (self.gen, img.copy())
                self.wake.set()

    def _take(self):
        """Use a finished search: start or restart tracking, refine the crop size, or undo a drifted crop."""
        with self.lock:
            found, self.found = self.found, None
        if found is None:
            return
        centre, size, inner = found
        if self.centre is None:
            self.centre, self.inner, self.prev, self.mid, self.bad = centre.copy(), inner, None, inner.mean(), 0
            self.sizes = self.sizes[-4:]
        far = np.linalg.norm(self.centre - centre, axis=1) > 0.35 * size
        self.centre[far] = centre[far]
        if far.any():
            self.prev = None
        self.sizes = (self.sizes + [size])[-9:]
        self.size = np.median(self.sizes, axis=0)  # fixed once settled, so the crop scale does not jitter

    # ---- one frame ----------------------------------------------------------------------------
    def step(self, img, t_ms):
        lost = self.centre is None
        every = 0 if lost else 200 if len(self.sizes) < 9 else self.recheck_ms
        if t_ms - self.asked >= every or t_ms < self.asked:
            self._ask(img, t_ms)
        self._take()
        if self.centre is None:
            return None
        H, W = img.shape[:2]
        size, n = self.size, len(self.views)
        line = None
        if self.cut == "seam":
            keep = 0.13 * size.mean()
            xl, xr = self.inner[1] + keep, self.inner[0] - keep
            if xr - xl < 30:
                xl, xr = (xl + xr) / 2 - 15, (xl + xr) / 2 + 15
            cy, s = self.centre[:, 1].mean(), size.mean()
            line = seam(img, xl, xr, cy - .33 * s, cy + .15 * s, self.mid, 0.06 * s)
        if line is None:
            line = np.full(H, self.inner.mean(), np.float32)
            self.mid = float(line[0])
        else:
            a, b = int(max(cy - .33 * s, 0)), int(min(cy + .15 * s, H))
            self.mid += 0.3 * (float(np.median(line[a:b])) - self.mid)
        Ms = []
        for h in (0, 1):
            c = self.centre[h]
            for v, (scale, deg) in enumerate(self.views):
                M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), deg, 256 / (size[h] * scale))
                M[:, 2] += 128 - c
                crop = cv2.warpAffine(img, M, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(110, 110, 110))
                inv = cv2.invertAffineTransform(M)
                u = np.arange(256, dtype=np.float32)
                px = inv[0, 0] * u[None] + inv[0, 1] * u[:, None] + inv[0, 2]
                py = np.clip(inv[1, 0] * u[None] + inv[1, 1] * u[:, None] + inv[1, 2], 0, H - 1).astype(np.int32)
                right = px > line[py]
                crop[~right if h == 0 else right] = 110
                self.X[h * n + v] = ((crop[:, :, ::-1] - MEAN) / STD).transpose(2, 0, 1)
                Ms.append(M)
        P = []
        for m in self.sess:
            (x, sx), (y, sy) = map(decode, m.run(None, {"input": self.X}))
            xy = np.stack([(np.stack([x[j], y[j]], 1) - M[:, 2]) @ np.linalg.inv(M[:, :2]).T for j, M in enumerate(Ms)])
            P.append(np.concatenate([xy, np.minimum(sx, sy)[..., None]], -1).reshape(2, n, 21, 3))
        P = np.concatenate(P, 1)
        P = unflip(P.swapaxes(0, 1))[0].swapaxes(0, 1)
        xy, conf = (P[:, 0, :, :2], np.clip(P[:, 0, :, 2] / 0.6, 0, 1)) if P.shape[1] == 1 else self._fuse(P)
        self._follow(xy, conf, W)
        return None if self.centre is None else (xy, conf)

    def _fuse(self, P, pull=0.35):
        """One-frame version of landmarks.fuse: believe the cluster of views with most support near the last joint."""
        sigma, reach = 12.0 * self.size.mean() / 600, 40.0 * self.size.mean() / 600
        X, s = P[..., :2].transpose(0, 2, 1, 3), np.clip(P[..., 2], 0.02, 1).transpose(0, 2, 1)
        d = np.linalg.norm(X[:, :, :, None] - X[:, :, None], axis=-1)
        cost = -np.log((np.exp(-d ** 2 / (2 * sigma ** 2)) * s[:, :, None]).sum(-1) / s.sum(-1, keepdims=True) + 1e-3)
        if self.prev is not None:
            cost += pull * np.minimum(np.linalg.norm(X - self.prev[:, :, None], axis=-1) / reach, 4)
        c = np.take_along_axis(X, cost.argmin(-1)[..., None, None], 2)
        for _ in range(3):
            w = s * np.exp(-np.linalg.norm(X - c, axis=-1) ** 2 / (2 * sigma ** 2))
            c = ((w[..., None] * X).sum(2) / w.sum(2)[..., None])[:, :, None]
        return c[:, :, 0], w.sum(-1) / s.sum(-1) * np.clip(np.median(s, -1) / 0.6, 0, 1)

    def _follow(self, xy, conf, W):
        """Aim the next crop from these joints; give up after 8 bad frames in a row."""
        lo, hi = xy.min(1), xy.max(1)
        c, reach = (lo + hi) / 2, (hi - lo).max(1) / self.size
        ok = (np.median(conf, 1) > 0.25) & (reach > 0.4) & (reach < 1.5)
        self.centre = np.where(ok[:, None], self.centre + 0.25 * (c - self.centre), self.centre)
        inner = np.array([xy[0, 6, 0], xy[1, 6, 0]])
        self.inner = np.where(ok, self.inner + 0.25 * (inner - self.inner), self.inner)
        apart = self.centre[0, 0] - self.centre[1, 0] > 0.1 * W
        self.bad = 0 if ok.all() and apart else self.bad + 1
        self.prev = xy.copy()
        if self.bad >= 8:
            self.centre, self.asked = None, -1e9
