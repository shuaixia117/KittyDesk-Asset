"""镜头漂移和落位。先把每一帧的镜头动作扣掉，再用整段共用的一个比例和位置放进画布，猫自己的动作原样留着。"""
import numpy as np

from .canvas import STILL, Place
from .imgops import F, blur, gradient, gray, grow, sample, shrink


def fit(ref, img, weight, start=STILL, sigmas=(8, 4, 2, 1), zoom=True, limit=40000):
    """求 Place，使 img(p·scale + 偏移) ≈ ref(p)。允许整体明暗不同，对局部动了的部分不敏感。返回 Place 和相关系数。"""
    y, x = np.nonzero(weight > 0)
    if len(y) < 200:
        return start, 0.0
    if len(y) > limit:
        pick = np.random.default_rng(0).choice(len(y), limit, replace=False)
        y, x = y[pick], x[pick]
    w0 = weight[y, x].astype(np.float64)
    cx, cy = float((x * w0).sum() / w0.sum()), float((y * w0).sum() / w0.sum())
    half = .5 * start.scale - .5
    s, tx, ty = start.scale, start.left + half + start.scale * cx, start.top + half + start.scale * cy     # 绕猫的中心缩放，几个量互不牵扯
    corr = 0.0
    for sigma in sigmas:
        a, b = blur(ref, sigma), blur(img, sigma * max(1.0, s))
        gy, gx = gradient(b)
        t = a[y, x].astype(np.float64)
        for _ in range(12):
            u, v = (x - cx) * s + tx, (y - cy) * s + ty
            i = sample(b, v, u).astype(np.float64)
            keep = (u > 1) & (v > 1) & (u < img.shape[1] - 2) & (v < img.shape[0] - 2)
            m = np.stack([i, np.ones_like(i)], 1)[keep]
            k = np.linalg.lstsq(m * w0[keep, None], t[keep] * w0[keep], rcond=None)[0]
            r = t - k[0] * i - k[1]
            scale = 1.4826 * np.median(np.abs(r[keep])) + 1e-4
            w = w0 * keep / (1 + (r / (2 * scale)) ** 2)
            dx, dy = k[0] * sample(gx, v, u), k[0] * sample(gy, v, u)
            j = np.stack([dx, dy] + ([dx * (x - cx) + dy * (y - cy)] if zoom else []), 1)
            h = (j * w[:, None]).T @ j
            step = np.linalg.solve(h + np.eye(len(h)) * 1e-9 * np.trace(h), (j * w[:, None]).T @ r)
            tx, ty = tx + step[0], ty + step[1]
            s = s + (step[2] if zoom else 0)
            if abs(step[0]) + abs(step[1]) < .004 and (not zoom or abs(step[2]) * np.std(x) < .004):
                break
        q = i[keep] - np.average(i[keep], weights=w[keep])
        z = t[keep] - np.average(t[keep], weights=w[keep])
        corr = float((w[keep] * q * z).sum() / np.sqrt((w[keep] * q * q).sum() * (w[keep] * z * z).sum() + 1e-20))
    # 上面按像素序号算，Place 按像素边缘算，两者差半个像素
    return Place(float(s), float(tx - s * cx + .5 - .5 * s), float(ty - s * cy + .5 - .5 * s)), corr


def camera(ref, frame, weight, start=STILL):
    """这一帧相对参考帧的镜头漂移。weight 是不该动的地方：有纹理的背景，或贴着地面的身体下部。"""
    return fit(ref, frame, weight, start, sigmas=(4, 2, 1))


def still_part(mask, low=.12):
    """猫身上最不该动的一块：贴地的一条，去掉毛边。取高了会把呼吸、点头当成镜头在动。"""
    ys = np.nonzero(mask.any(1))[0]
    top, bottom = ys[0], ys[-1]
    m = shrink(mask, 10)
    m[: int(bottom - (bottom - top) * low)] = False
    return m


def landing(pose, frame, mask=None, start=None):
    """把参考帧对到画布上。pose 是画布大小的 RGBA 参考姿势，只比身体内部的花纹，不拿它的边缘。

    起点由粗蒙版的大小和重心推，或者由调用方给一个大概的位置。"""
    solid = pose[..., 3] > 252
    if start is None:
        ys, xs = np.nonzero(solid)
        my, mx = np.nonzero(mask)
        s = np.sqrt(len(my) / max(1, len(ys)))
        start = Place(float(s), float(mx.mean() - s * xs.mean()), float(my.mean() - s * ys.mean()))
    inner = shrink(solid, 4).astype(F)
    return fit(gray(pose[..., :3].astype(F) / 255), gray(frame), inner, start, sigmas=(5, 3, 1.5, .7))


def by_anchor(mask, anchor, height):
    """没有参考姿势时，按脚底和体高落位。只用参考帧的粗蒙版算一次。"""
    ys = np.nonzero(mask.sum(1) > 3)[0]
    foot = ys[-1] + 1
    scale = (foot - ys[0]) / height
    xs = np.nonzero(mask[max(0, int(foot - .08 * height * scale)):foot].any(0))[0]
    return Place(float(scale), float((xs[0] + xs[-1] + 1) / 2 - anchor[0] * scale), float(foot - anchor[1] * scale))


def around(mask, pad):
    """外框加边，作为只处理这一块的切片。"""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return slice(max(0, ys.min() - pad), min(h, ys.max() + 1 + pad)), slice(max(0, xs.min() - pad), min(w, xs.max() + 1 + pad))


def outside(mask, pad):
    return ~grow(mask, pad)
