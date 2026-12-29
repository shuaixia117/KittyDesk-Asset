"""跨帧稳定。只动看不清的毛边：清楚的地方以本帧为准，眨眼、耳动、尾摆这类变化大的地方也不掺前后帧，免得拖影。"""
import numpy as np

from .canvas import resample
from .imgops import F, box, gradient, gray, sample


def flow(a, b, r=9, rounds=3, most=3.0):
    """从 a 到 b 的小位移，逐窗口最小二乘。镜头漂移已经扣掉，这里只剩毛自己的微动。"""
    h, w = a.shape
    y, x = np.mgrid[0:h, 0:w].astype(F)
    u = np.zeros((h, w), F)
    v = np.zeros((h, w), F)
    gy, gx = gradient(a)
    xx, xy, yy = box(gx * gx, r), box(gx * gy, r), box(gy * gy, r)
    soft = 1e-5
    det = (xx + soft) * (yy + soft) - xy * xy
    for _ in range(rounds):
        d = a - sample(b, y + v, x + u)
        dx, dy = box(gx * d, r), box(gy * d, r)
        u = np.clip(u + ((yy + soft) * dx - xy * dy) / det, -most, most)
        v = np.clip(v + ((xx + soft) * dy - xy * dx) / det, -most, most)
    return u, v


def shift(a, here, there):
    """把另一帧搬到这一帧的镜头位置。here、there 是两帧各自的镜头漂移。"""
    k = there.scale / here.scale
    out = resample(a, a.shape[:2], k, there.left - here.left * k, there.top - here.top * k, 'cubic')
    return out


def steady(alpha, spread, rgb, noise, others, most=.5):
    """others：[(alpha, rgb)]，已经搬到本帧镜头位置。返回稳定后的 alpha 和实际掺了多少。"""
    if not others:
        return alpha, np.zeros_like(alpha)
    unsure = np.clip((spread - .0008) / .008, 0, 1)
    edge = (box(alpha, 1) > .01) & (box(alpha, 1) < .99)
    g = gray(rgb)
    y, x = np.mgrid[0:g.shape[0], 0:g.shape[1]].astype(F)
    total, mixed = np.ones_like(alpha), alpha.copy()
    for a2, rgb2 in others:
        u, v = flow(g, gray(rgb2))
        c2 = sample(rgb2, y + v, x + u)
        far = np.sqrt((box(rgb - c2, 1) ** 2).sum(2))
        same = np.exp(-(far / (2.5 * noise + .006)) ** 2)
        w = most * unsure * same * edge
        mixed += w * sample(a2, y + v, x + u)
        total += w
    return np.clip(mixed / total, 0, 1), total - 1
