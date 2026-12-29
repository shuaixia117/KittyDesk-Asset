"""只依赖 numpy 的图像小工具。数组都是 float32，形状 (高, 宽) 或 (高, 宽, 通道)。"""
import numpy as np

F = np.float32


def _pad(a, r, axis):
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    return np.pad(a, pad, mode='edge')


def box(a, r):
    """(2r+1)² 均值，边缘按最近像素延伸。"""
    a = np.asarray(a, F)
    n = 2 * r + 1
    for axis in (0, 1):
        p = _pad(a, r, axis)
        if r <= 2:
            out = sum(p[_cut(axis, i, i + a.shape[axis])] for i in range(n))
        else:
            c = np.cumsum(p, axis=axis, dtype=np.float64)
            zero = np.zeros_like(c[_cut(axis, 0, 1)])
            c = np.concatenate([zero, c], axis=axis)
            out = c[_cut(axis, n, n + a.shape[axis])] - c[_cut(axis, 0, a.shape[axis])]
        a = (out / n).astype(F)
    return a


def _cut(axis, lo, hi):
    return (slice(lo, hi),) if axis == 0 else (slice(None), slice(lo, hi))


def blur(a, sigma):
    """高斯模糊。sigma 小时直接卷积，大时用三次均值近似。"""
    if sigma <= 0:
        return np.asarray(a, F)
    if sigma > 4:
        r = max(1, int(round((np.sqrt(4 * sigma * sigma + 1) - 1) / 2)))
        return box(box(box(a, r), r), r)
    a = np.asarray(a, F)
    r = int(np.ceil(3 * sigma))
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma * sigma))
    k = (k / k.sum()).astype(F)
    for axis in (0, 1):
        p = _pad(a, r, axis)
        a = sum(w * p[_cut(axis, i, i + a.shape[axis])] for i, w in enumerate(k))
    return a


def grow(m, r):
    """方形膨胀 r 像素。"""
    m = np.asarray(m, bool)
    for axis in (0, 1):
        left = r
        step = 1
        while left > 0:
            s = min(step, left)
            p = np.zeros_like(m)
            q = np.zeros_like(m)
            p[_cut(axis, s, m.shape[axis])] = m[_cut(axis, 0, m.shape[axis] - s)]
            q[_cut(axis, 0, m.shape[axis] - s)] = m[_cut(axis, s, m.shape[axis])]
            m = m | p | q
            left -= s
            step = s * 2 + 1 if s == step else s
    return m


def shrink(m, r):
    return ~grow(~np.asarray(m, bool), r)


def label(m):
    """八连通标号。返回标号图（0 为背景）和各块面积，面积下标与标号一致。"""
    m = np.asarray(m, bool)
    h, w = m.shape
    edge = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    ys, starts = np.nonzero(edge == 1)
    _, ends = np.nonzero(edge == -1)
    n = len(ys)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    row = np.searchsorted(ys, np.arange(h + 1))
    for y in range(1, h):
        i, j = row[y - 1], row[y]
        ie, je = row[y], row[y + 1]
        while i < ie and j < je:
            if starts[i] <= ends[j] and starts[j] <= ends[i]:
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            if ends[i] < ends[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(i) for i in range(n)], int) if n else np.zeros(0, int)
    ids, inv = np.unique(roots, return_inverse=True)
    out = np.zeros((h, w), np.int32)
    area = np.zeros(len(ids) + 1, int)
    for y, s, e, k in zip(ys, starts, ends, inv):
        out[y, s:e] = k + 1
        area[k + 1] += e - s
    return out, area


def largest(m):
    ids, area = label(m)
    return ids == int(np.argmax(area)) if len(area) > 1 else np.zeros_like(m, bool)


def fill_holes(m, limit=None):
    """补上被包住的洞。limit 限制能补多大的洞。"""
    ids, area = label(~np.asarray(m, bool))
    outside = np.unique(np.concatenate([ids[0], ids[-1], ids[:, 0], ids[:, -1]]))
    inner = np.ones(len(area), bool)
    inner[outside] = False
    inner[0] = False
    if limit is not None:
        inner &= area <= limit
    return m | inner[ids]


def shrink_half(a):
    h, w = a.shape[:2]
    if h % 2 or w % 2:
        a = np.pad(a, [(0, h % 2), (0, w % 2)] + [(0, 0)] * (a.ndim - 2), mode='edge')
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def enlarge(a, shape):
    """双线性放大一倍，裁到 shape。"""
    h, w = shape
    y = np.clip((np.arange(h) - .5) / 2, 0, a.shape[0] - 1)
    x = np.clip((np.arange(w) - .5) / 2, 0, a.shape[1] - 1)
    y0, x0 = y.astype(int), x.astype(int)
    y1, x1 = np.minimum(y0 + 1, a.shape[0] - 1), np.minimum(x0 + 1, a.shape[1] - 1)
    ext = (slice(None), None) + (None,) * (a.ndim - 2)
    fy = (y - y0).astype(F)[ext]
    fx = (x - x0).astype(F)[(slice(None),) + (None,) * (a.ndim - 2)]
    rows = a[y0] * (1 - fy) + a[y1] * fy
    return rows[:, x0] * (1 - fx) + rows[:, x1] * fx


def fill(color, weight, floor=1e-3):
    """按权重把颜色铺满全图：权重大的地方保持原样，权重为零的地方由周围平滑补出。"""
    w = np.asarray(weight, F)
    levels = [(color * w[..., None], w)]
    while min(levels[-1][1].shape) > 1:
        c, w = levels[-1]
        c, w = shrink_half(c), shrink_half(w)
        peak = np.maximum(w, 1e-12)
        gain = np.minimum(1, peak * 4) / peak   # 越往上越满，孤零零的几个点也能传开
        levels.append((c * gain[..., None], w * gain))
    c, w = levels[-1]
    out = c / np.maximum(w, 1e-6)[..., None]
    for c, w in reversed(levels[:-1]):
        up = enlarge(out, w.shape)
        k = np.clip(w, 0, 1)[..., None]
        out = up * (1 - k) + c / np.maximum(w, floor)[..., None] * k
    return out.astype(F)


def sample(a, y, x):
    """双线性取样，越界取边缘。"""
    h, w = a.shape[:2]
    y, x = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)
    y0, x0 = np.minimum(y.astype(int), h - 2), np.minimum(x.astype(int), w - 2)
    fy, fx = (y - y0).astype(F), (x - x0).astype(F)
    if a.ndim == 3:
        fy, fx = fy[..., None], fx[..., None]
    return (a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx) * (1 - fy) + (a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx) * fy


def gray(rgb):
    return rgb @ np.array([.299, .587, .114], F)


def gradient(a):
    gy = np.zeros_like(a)
    gx = np.zeros_like(a)
    gy[1:-1] = (a[2:] - a[:-2]) / 2
    gx[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / 2
    return gy, gx
