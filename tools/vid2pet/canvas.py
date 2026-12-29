"""视频坐标和素材画布之间的换算与重采样。颜色一律先预乘再缩放，免得透明处的颜色混进毛边。"""
from dataclasses import dataclass

import numpy as np

from .imgops import F


@dataclass(frozen=True)
class Place:
    """画布上的点 (x, y) 在视频里的位置是 (x·scale + left, y·scale + top)。整段共用一份，不按每帧外框改。"""
    scale: float
    left: float
    top: float

    def then(self, cam):
        """叠加这一帧的镜头漂移。cam 把参考帧坐标变成这一帧坐标：p' = p·cam.scale + 偏移。"""
        return Place(self.scale * cam.scale, self.left * cam.scale + cam.left, self.top * cam.scale + cam.top)


STILL = Place(1, 0, 0)


def _cubic(x, b, c):
    x = np.abs(x)
    near = ((12 - 9 * b - 6 * c) * x ** 3 + (-18 + 12 * b + 6 * c) * x ** 2 + (6 - 2 * b)) / 6
    far = ((-b - 6 * c) * x ** 3 + (6 * b + 30 * c) * x ** 2 + (-12 * b - 48 * c) * x + (8 * b + 24 * c)) / 6
    return np.where(x < 1, near, np.where(x < 2, far, 0))


KERNELS = {
    'area': (.5, lambda x: (np.abs(x) <= .5).astype(float)),
    'linear': (1, lambda x: np.maximum(0, 1 - np.abs(x))),
    'mitchell': (2, lambda x: _cubic(x, 1 / 3, 1 / 3)),
    'cubic': (2, lambda x: _cubic(x, 0, .5)),
    'lanczos': (3, lambda x: np.where(np.abs(x) < 3, np.sinc(x) * np.sinc(x / 3), 0)),
}


def _taps(count, limit, step, start, kernel):
    """目标第 i 个像素取源里哪几个像素、各占多少。step 是目标一个像素对应源里几个。"""
    radius, f = KERNELS[kernel]
    wide = max(1.0, step)
    centre = (np.arange(count) + .5) * step + start
    n = int(np.ceil(radius * wide * 2)) + 2
    first = np.floor(centre - radius * wide - .5).astype(int)
    at = first[:, None] + np.arange(n)
    if kernel == 'area':       # 按真正盖住的长度算，缩放比不是整数时也准
        lo, hi = centre[:, None] - wide / 2, centre[:, None] + wide / 2
        w = np.maximum(0, np.minimum(at + 1, hi) - np.maximum(at, lo))
    else:
        w = f((at + .5 - centre[:, None]) / wide)
    w = w / w.sum(1, keepdims=True)
    inside = (at >= 0) & (at < limit)
    return np.clip(at, 0, limit - 1), (w * inside).astype(F)


def resample(a, shape, step, left, top, kernel='area'):
    """把 a 缩放到 shape。step、left、top 的含义见 Place；画面以外按零（透明）处理。"""
    h, w = shape
    at, k = _taps(w, a.shape[1], step, left, kernel)
    ext = (slice(None), None) if a.ndim == 3 else (slice(None),)
    rows = np.zeros((a.shape[0], w) + a.shape[2:], F)
    for j in range(at.shape[1]):
        rows += a[:, at[:, j]] * (k[:, j][:, None] if a.ndim == 3 else k[:, j])
    at, k = _taps(h, a.shape[0], step, top, kernel)
    out = np.zeros((h, w) + a.shape[2:], F)
    for j in range(at.shape[1]):
        out += rows[at[:, j]] * k[:, j][:, None][..., None] if a.ndim == 3 else rows[at[:, j]] * k[:, j][:, None]
    del ext
    return out


def to_canvas(alpha, color, place, size, kernel='area'):
    """视频分辨率的 alpha 和前景色 → 画布大小的 RGBA（uint8，非预乘，全透明处颜色清零）。"""
    w, h = size
    p = np.concatenate([color * alpha[..., None], alpha[..., None]], 2)
    p = resample(p, (h, w), place.scale, place.left, place.top, kernel)
    return pack(p)


def pack(p):
    """预乘 float RGBA → 非预乘 uint8 RGBA。"""
    a = np.clip(p[..., 3], 0, 1)
    q = np.round(a * 255).astype(np.uint8)
    c = np.clip(p[..., :3] / np.maximum(a, 1e-4)[..., None], 0, 1)
    out = np.dstack([np.round(c * 255).astype(np.uint8), q])
    out[q == 0] = 0
    return out


def premultiplied(rgba):
    a = np.asarray(rgba, F) / 255
    return np.dstack([a[..., :3] * a[..., 3:], a[..., 3]])


def over(p, bg):
    """预乘 RGBA 叠在底色或底图上。"""
    return p[..., :3] + (1 - p[..., 3:]) * bg


def fps_durations(count, fps=16):
    """按累计时间取整分配每帧毫秒，16 fps 就是 62 和 63 交替，总时长不走样。"""
    edge = [int(i * 1000 / fps) for i in range(count + 1)]
    return [b - a for a, b in zip(edge, edge[1:])]
