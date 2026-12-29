"""毛发优先的抠像：先有稳定的粗蒙版和背景底图，再逐像素估计连续 alpha 和前景本色。

背景固定不动，所以先还原底图 B，每个像素只剩 I = αF + (1-α)B 里的 α 和 F。F 从旁边可信的毛里挑一批候选，
看哪些解释得通；候选给出的 α 越分散，说明这里越看不清，就越听周围结构的（闭式抠图的局部颜色线模型）。
"""
from dataclasses import dataclass, replace

import numpy as np

from .imgops import F, blur, box, fill, fill_holes, gradient, gray, grow, label, largest, shrink


@dataclass
class Settings:
    """像素数都按 1080 高的视频写，换分辨率时按比例缩放。"""
    margin: float = .04          # 画面四周这么宽一圈一定是背景
    core: int = 18               # 第一遍只信粗蒙版往里这么深的毛色
    reach: int = 34              # 粗蒙版往外多远还可能有毛
    skin: int = 3                # 结实的身体往里多深才开始偏向不透明；毛丝太细，不受影响
    pull: float = 40             # 偏向不透明的力度
    shades: float = 1e-4         # 毛色允许的起伏（方差）
    span: float = .3             # 找毛色时有多看重近处
    empty: float = 1             # 与底图只差一点噪声时，有多倾向于算背景
    quiet: float = .003          # 噪声下限，压缩视频至少有这么多
    like: float = .06            # 与底图差不到这么多的地方，不当作可信毛色
    data: float = .15            # 逐像素估计说了算的程度，越小越信周围结构
    eps: float = 2e-5            # 局部颜色线模型的正则
    steps: int = 50              # 每遍共轭梯度最多迭代次数
    passes: int = 2


def scaled(st, k):
    """换到另一种视频高度。"""
    return replace(st, core=max(3, round(st.core * k)), reach=max(6, round(st.reach * k)), skin=max(1, round(st.skin * k)))


# ---- 底图 ----

def surface(rgb, known):
    """用已知背景拟合一张二次曲面。返回曲面和去掉曲面后的标准差。"""
    h, w = known.shape
    y, x = np.nonzero(known)
    if len(y) > 60000:
        pick = np.random.default_rng(0).choice(len(y), 60000, replace=False)
        y, x = y[pick], x[pick]

    def basis(y, x):
        u, v = (x / w - .5).astype(F), (y / h - .5).astype(F)
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)
    a, c = basis(y, x), rgb[y, x]
    keep = np.ones(len(y), bool)
    for _ in range(4):
        k, *_ = np.linalg.lstsq(a[keep], c[keep], rcond=None)
        r = np.abs(c - a @ k).max(1)
        keep = r <= max(3 * np.median(r[keep]), 1 / 255)
    yy, xx = np.mgrid[0:h, 0:w]
    s = (basis(yy.ravel(), xx.ravel()) @ k).reshape(h, w, 3).astype(F)
    r = c[keep] - a[keep] @ k
    return s, float(np.sqrt((r ** 2).mean()))


def shaded(rgb, plate, known, shadow=None):
    """底色不完全均匀时，按看得见的背景修正底图，只取变化缓慢的部分。地上的影子边缘收得急，那一片取细一些。"""
    def follow(known, s):
        k = known.astype(F)
        near = blur(k, s)
        soft = blur(np.where(known[..., None], rgb - plate, 0), s) / np.maximum(near, .02)[..., None]
        return fill(soft, (near > .3).astype(F))
    d = follow(known if shadow is None else known | shadow, 8)
    if shadow is not None and shadow.any():
        k = np.clip(blur(grow(shadow, 12).astype(F), 4), 0, 1)[..., None]
        d = d * (1 - k) + follow(known | shadow, 2) * k
    return np.clip(plate + d, 0, 1).astype(F)


def noise_level(rgb, known):
    """逐像素噪声：二阶差分的中位数，不受底纹里缓慢变化的影响。"""
    d = (rgb[1:-1, 1:-1] * 4 - rgb[:-2, 1:-1] - rgb[2:, 1:-1] - rgb[1:-1, :-2] - rgb[1:-1, 2:]) / np.sqrt(20)
    v = np.abs(d)[known[1:-1, 1:-1]]
    return float(max(np.median(v) * 1.4826, .6 / 255))


# ---- 粗蒙版 ----

def rough(rgb, st):
    """纯色背景用：与背景曲面差得多的一整块。阴影只是变暗、没有毛的纹理，单独认出来。"""
    h, w = rgb.shape[:2]
    m = max(4, int(min(h, w) * st.margin))
    ring = np.ones((h, w), bool)
    ring[m:-m, m:-m] = False
    s, spread = surface(rgb, ring)
    d = rgb - s
    sigma = max(spread, noise_level(rgb, ring))
    far = np.sqrt((box(d, 2) ** 2).sum(2))
    gain = (rgb * s).sum(2) / np.maximum((s * s).sum(2), 1e-6)
    tint = np.sqrt((box(rgb - gain[..., None] * s, 2) ** 2).sum(2))
    lum = blur(gray(rgb), 1.2)
    lively = blur(np.abs(lum - blur(lum, 4)), 4)            # 只看细纹理；影子再深也是缓慢变化的
    flat = np.median(lively[ring])
    shade = (gain < 1) & (gain > .4) & (tint < 3.5 * sigma + .012) & (lively < 3 * flat + .002)
    hit = far > 4 * sigma + .012
    m = largest(shrink(grow(hit & ~shade, 3), 3))
    m = fill_holes(m)
    ids, area = label(shrink(m, 2))
    keep = np.zeros(len(area), bool)
    keep[1:] = area[1:] > .02 * area.max()
    m = fill_holes(grow(keep[ids], 2)) & m
    thin = blur(np.abs(lum - blur(lum, 2)), 1.5)
    close = (gain < 1) & (gain > .4) & (np.sqrt((blur(rgb - gain[..., None] * s, 1) ** 2).sum(2)) < 3 * sigma + .008) & (thin < 3 * np.median(thin[ring]) + .0015)
    shadow = ground_shadow(m, shade & hit, close)
    return m & ~shadow, s, sigma, shadow


def ground_shadow(mask, dark, close, off=5, reach=5):
    """落在身体下半截旁边的影子：比底色暗，颜色和底色一致，成片而且没有毛的纹理。

    先在粗蒙版外面认出一整片，再一点点往脚边推，推到有毛色或毛纹的地方为止。"""
    y = np.nonzero(mask.any(1))[0]
    none = np.zeros_like(mask)
    if not len(y):
        return none
    low = none.copy()
    low[int(y[0] + .7 * (y[-1] - y[0])):] = True
    seed = shrink(dark & low & ~grow(mask, off), 4)
    if seed.sum() < 200:
        return none
    close = shrink(close & low, 1)
    m = grow(seed, 4) & low & ~grow(mask, off) | seed
    for _ in range(reach):
        m = grow(m, 4) & (close | m)
    return m


def split(rgb, inner, outer, near=60, groups=12):
    """背景有花纹时，凭颜色和纹理把猫和背景大致分开。inner 里是猫，outer 外是背景，中间按两边各像多少来定。"""
    y = gray(rgb)
    parts = [blur(rgb, 1.5), blur(rgb, 4)]
    for s in (2, 5):
        m = blur(y, s)
        parts.append(np.sqrt(np.maximum(blur(y * y, s) - m * m, 0))[..., None])
    gy, gx = gradient(blur(y, 1))
    e = blur(np.stack([gx * gx, gy * gy, gx * gy], -1), 4)
    t = e[..., 0] + e[..., 1]
    parts += [np.sqrt(t)[..., None], (np.sqrt((e[..., 0] - e[..., 1]) ** 2 + 4 * e[..., 2] ** 2) / np.maximum(t, 1e-6))[..., None]]
    f = np.concatenate(parts, 2)
    rng = np.random.default_rng(0)

    def draw(m):
        a, b = np.nonzero(m)
        k = rng.choice(len(a), min(20000, len(a)), replace=False)
        return f[a[k], b[k]].astype(np.float64)
    cat, back = draw(inner & ~shrink(inner, near)), draw(~outer & grow(outer, near) & ~grow(outer, 3))
    mu, sd = back.mean(0), back.std(0) + 1e-6
    cat, back = (cat - mu) / sd, (back - mu) / sd

    def model(z, soft):
        c = np.cov(z.T) + np.eye(z.shape[1]) * soft
        return z.mean(0), np.linalg.inv(c), np.linalg.slogdet(c)[1]

    def score(q, m):
        d = q - m[0]
        return -.5 * ((d @ m[1]) * d).sum(1) - .5 * m[2]
    centre = cat[rng.choice(len(cat), groups, replace=False)]
    for _ in range(15):
        own = ((cat[:, None] - centre[None]) ** 2).sum(2).argmin(1)
        centre = np.stack([cat[own == j].mean(0) if (own == j).sum() > 20 else centre[j] for j in range(groups)])
    a, b = np.nonzero(outer & ~inner)
    q = (f[a, b] - mu) / sd
    v = np.stack([score(q, model(cat[own == j], .05)) + np.log((own == j).mean()) for j in range(groups) if (own == j).sum() > 60], 1)
    top = v.max(1)
    p = np.full(inner.shape, -8, F)
    p[inner] = 8
    p[a, b] = np.clip(top + np.log(np.exp(v - top[:, None]).sum(1)) - score(q, model(back, .02)), -8, 8)
    return solidify(fill_holes(largest(blur(p, 3) > 0)), 5)


# ---- 逐像素候选 ----

def candidates(rgb, trust, cell):
    """把可信的毛按格子归类，每格留暗、中、亮三种代表色。"""
    h, w = trust.shape
    gh, gw = h // cell + 1, w // cell + 1
    y, x = np.nonzero(trust)
    g = (y // cell) * gw + x // cell
    c = rgb[y, x]
    lum = gray(c)
    order = np.lexsort((lum, g))
    g, c = g[order], c[order]
    ids, start, count = np.unique(g, return_index=True, return_counts=True)
    ok = count >= 4
    ids, start, count = ids[ok], start[ok], count[ok]
    out = np.full((3, gh * gw, 3), np.nan, F)
    total = np.concatenate([np.zeros((1, 3)), np.cumsum(c, 0, dtype=np.float64)])
    for k, (lo, hi) in enumerate(((0, .25), (.3, .7), (.75, 1))):
        a = start + np.floor(count * lo).astype(int)
        b = np.maximum(a + 1, start + np.ceil(count * hi).astype(int))
        out[k, ids] = ((total[b] - total[a]) / (b - a)[:, None]).astype(F)
    return out.reshape(3, gh, gw, 3)


def depth(m, most=40):
    """往里多深（方形距离），到 most 为止。"""
    d = np.zeros(m.shape, F)
    for _ in range(most):
        if not m.any():
            break
        d += m
        m = shrink(m, 1)
    return d


def estimate(rgb, plate, sigma, unknown, trust, deep, st, cell=12, span=4):
    """每个未知像素的 α 及其方差。sigma 可以逐像素给，底图没把握的地方大一些。"""
    y, x = np.nonzero(unknown)
    i, b = rgb[y, x], plate[y, x]
    s2 = (np.broadcast_to(sigma, unknown.shape)[y, x] ** 2).astype(F)
    tones = candidates(rgb, trust, cell)
    gh, gw = tones.shape[1:3]
    cy, cx = y // cell, x // cell
    pull = st.pull * np.clip((deep[y, x] - st.skin) / 10, 0, 1)
    diff = i - b
    wide = 2 * (span * cell * st.span) ** 2
    # 第一个候选是“这里就是背景”
    parts = [((diff * diff).sum(1) / (6 * s2) - st.empty + pull, np.zeros(len(y), F), np.ones(len(y), F))]
    best = parts[0][0].copy()
    close = np.full(len(y), 1e9, F)
    for dy in range(-span, span + 1):
        for dx in range(-span, span + 1):
            yy, xx = cy + dy, cx + dx
            inside = (yy >= 0) & (yy < gh) & (xx >= 0) & (xx < gw)
            yy, xx = np.clip(yy, 0, gh - 1), np.clip(xx, 0, gw - 1)
            far = (((yy + .5) * cell - y) ** 2 + ((xx + .5) * cell - x) ** 2) / wide
            for k in range(3):
                f = tones[k, yy, xx] - b
                ff = (f * f).sum(1)
                a = np.clip((diff * f).sum(1) / np.maximum(ff, 1e-6), 0, 1)
                r = ((diff - a[:, None] * f) ** 2).sum(1)
                ok = inside & np.isfinite(ff)
                cost = np.where(ok, r / (6 * s2 + st.shades * a * a) + far + pull * (1 - a), 1e9).astype(F)
                close = np.minimum(close, np.where(ok, far, 1e9))
                best = np.minimum(best, cost)
                parts.append((cost, np.nan_to_num(a), np.nan_to_num(ff, nan=1e-6)))
    total, mean, square = np.full(len(y), 1e-20, F), np.zeros(len(y), F), np.zeros(len(y), F)
    for n, (cost, a, ff) in enumerate(parts):
        w = np.exp(-np.minimum(cost - best, 60)) * (1 if n else 6)
        total += w
        mean += w * a
        square += w * (a * a + s2 / np.maximum(ff, 1e-5))
    mean /= total
    var = np.maximum(square / total - mean * mean, 1e-5)
    lost = close > 1e8                      # 周围没有可信的毛
    alpha, spread = np.zeros(unknown.shape, F), np.zeros(unknown.shape, F)
    alpha[y, x] = np.where(lost, 0, mean)
    spread[y, x] = np.where(lost, .02, np.minimum(var * (1 + np.clip(best, 0, 20) * .15), .25))
    return alpha, spread


# ---- 闭式抠图：不建矩阵，用均值滤波做矩阵乘法 ----

class Laplacian:
    def __init__(self, guide, eps, r=1):
        self.r, self.g = r, guide
        self.m = box(guide, r)
        c = [guide[..., i] * guide[..., j] for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))]
        c = box(np.stack(c, -1), r)
        m = self.m
        xx, xy, xz, yy, yz, zz = (c[..., k] - m[..., i] * m[..., j] for k, (i, j) in enumerate(((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))))
        xx, yy, zz = xx + eps, yy + eps, zz + eps
        a, b, d = yy * zz - yz * yz, xz * yz - xy * zz, xy * yz - xz * yy
        det = xx * a + xy * b + xz * d
        e, f, g = xx * zz - xz * xz, xy * xz - xx * yz, xx * yy - xy * xy
        self.inv = np.stack([a, b, d, e, f, g], -1) / det[..., None]

    def __call__(self, p):
        """L·p，已除以窗口像素数。"""
        g, m, r, v = self.g, self.m, self.r, self.inv
        s = box(np.concatenate([p[..., None], g * p[..., None]], 2), r)
        mp = s[..., 0]
        cov = s[..., 1:] - m * mp[..., None]
        x, y, z = cov[..., 0], cov[..., 1], cov[..., 2]
        a = np.stack([v[..., 0] * x + v[..., 1] * y + v[..., 2] * z, v[..., 1] * x + v[..., 3] * y + v[..., 4] * z,
                      v[..., 2] * x + v[..., 4] * y + v[..., 5] * z], -1)
        b = mp - (a * m).sum(2)
        t = box(np.concatenate([a, b[..., None]], 2), r)
        return p - (t[..., :3] * g).sum(2) - t[..., 3]


def solve(guide, target, weight, start, free, eps, steps):
    """求 α：既贴着逐像素估计，又让局部结构连得上。只有 free 里的像素会变。"""
    lap = Laplacian(guide, eps)
    keep = free.astype(F)
    fixed = start * (1 - keep)
    x = start * keep

    def op(v):
        return (lap(v) + weight * v) * keep
    rhs = (weight * target - lap(fixed) - weight * fixed) * keep
    r = rhs - op(x)
    pre = keep / (weight + 1)
    z = r * pre
    p = z
    rz = float((r * z).sum(dtype=np.float64))
    first = rz
    for _ in range(steps):
        if rz <= 1e-7 * max(first, 1e-12):
            break
        q = op(p)
        k = rz / max(float((p * q).sum(dtype=np.float64)), 1e-20)
        x = x + k * p
        r = r - k * q
        z = r * pre
        new = float((r * z).sum(dtype=np.float64))
        p = z + (new / max(rz, 1e-20)) * p
        rz = new
    return np.clip(x + fixed, 0, 1)


def foreground(rgb, plate, alpha, sigma):
    """去掉背景溢色后的毛色。α 小的地方直接除会放大噪声，改用旁边毛色补。"""
    raw = np.clip((rgb - (1 - alpha[..., None]) * plate) / np.maximum(alpha, .02)[..., None], 0, 1)
    base = fill(raw, np.where(alpha > .93, 1, np.where(alpha > .5, .05 * alpha, 0)))
    s = np.broadcast_to(sigma, alpha.shape)
    trust = alpha ** 2 / (alpha ** 2 + (s / .05) ** 2 + .03)
    trust = trust * np.clip((alpha - .08) / .3, 0, 1)
    return base + (raw - base) * trust[..., None]


# ---- 有颜色的背景：毛色里不会有多少底色的色相，拿它约束 α 和毛色 ----

@dataclass
class Cast:
    """底色色相方向 along 上，毛色只在 low 到 high 之间；与它垂直的方向 across 上在 left 到 right 之间。"""
    along: np.ndarray
    across: np.ndarray
    low: float
    high: float
    left: float
    right: float

    def split(self, rgb):
        c = rgb - gray(rgb)[..., None]
        return c @ self.along, c @ self.across

    def plausible(self, q, slack=.03):
        return (q > min(0, self.left) - slack) & (q < max(0, self.right) + slack)


def cast(rgb, plate, core, least=.12):
    """从身体深处的毛色量出上面的范围。底色没有明显色相（灰、白、黑）时返回 None。"""
    b = (plate - gray(plate)[..., None])[~core].mean(0)
    if np.linalg.norm(b) < least or core.sum() < 500:
        return None
    along = b / np.linalg.norm(b)
    w = np.array(gray(np.eye(3, dtype=F)[None])[0])           # 灰度权重；色度平面与它垂直
    across = np.cross(along, w)
    across = (across / np.linalg.norm(across)).astype(F)
    k = Cast(along.astype(F), across, 0, 0, 0, 0)
    t, q = k.split(rgb[core])
    m = np.median(q)
    fur_ = np.abs(q - m) <= 4 * np.median(np.abs(q - m)) + .01          # 眼睛、鼻子不算毛
    t, q = t[fur_], q[fur_]
    k.low, k.high = (float(v) for v in np.percentile(t, (10, 90)))
    k.left, k.right = (float(v) for v in np.percentile(q, (2, 98)))
    return k


def features(rgb, solid, k, slack=.04):
    """静息姿态的原图里颜色鲜明、不像毛的地方：眼睛、鼻子。那里的蓝和粉是本来的颜色，不能当成底色修掉。

    灰色和深浅不同的毛都算毛，所以范围一直放宽到没有色相为止。"""
    t, q = k.split(rgb)
    odd = solid & ~(k.plausible(q, slack) & (t > min(0, k.low) - slack) & (t < max(0, k.high) + slack))
    return grow(blur(odd.astype(F), 1) > .3, 5)


def bound(alpha, rgb, plate, k, keep=None, slack=.03, r=2):
    """把 α 收到颜色说得通的范围里：再实就带底色，再透就会补出底色的反色。

    压缩视频的色度只有一半分辨率，所以只按小窗口的平均修正，细节保持原样。"""
    t, q = k.split(rgb)
    b = k.split(plate)[0]
    t, b, a = box(t, r), box(b, r), box(alpha, r)
    most = 1 - (t - k.high) / np.maximum(b - k.high, .05)
    least = 1 - (t - k.low) / np.maximum(b - k.low, .05)
    want = np.clip(a, np.clip(least - slack, 0, 1), np.clip(most + slack, 0, 1))
    ok = k.plausible(box(q, r))
    if keep is not None:
        ok &= ~keep
    return np.where(ok, np.clip(alpha + want - a, 0, 1), alpha).astype(F)


def neutral(color, alpha, k, keep=None):
    """透出底色的毛里，还多出来或补过头的色相收回到正常范围。完全不透明的地方就是原来的颜色，不动。"""
    t, q = k.split(color)
    ok = k.plausible(q)
    if keep is not None:
        ok &= ~keep
    thin = np.clip((1 - box(alpha, 2)) / .1, 0, 1)
    off = np.where(ok, np.clip(t, k.low, k.high) - t, 0) * thin
    return np.clip(color + off[..., None] * k.along, 0, 1).astype(F)


# ---- 合在一起 ----

def solidify(m, r=4):
    """去掉毛丝，只留结实的一整块。"""
    return fill_holes(largest(grow(shrink(m, r), r) & m))


def fur(rgb, plate, noise, mask, st, inner=None, outer=None):
    """精细抠像。plate 为 None 表示底图看不全（有纹理的背景），边抠边补。返回 alpha、不确定程度和底图。

    mask 是粗蒙版；inner、outer 可以直接给出“肯定是猫”和“猫不会超出”的范围，这时不再从 mask 推。"""
    far = ~outer if outer is not None else ~grow(mask, st.reach)
    patchy = plate is None
    sigma = max(noise, st.quiet)
    if patchy:
        body = split(rgb, inner, outer)
        inner, far = inner | shrink(body, 10), far | ~grow(body, 14)
        plate, sigma = patch(rgb, far, noise, st)
    like = np.sqrt((box(rgb - plate, 1) ** 2).sum(2)) < st.like
    if inner is not None:
        solid, deep = inner, depth(inner) + st.core
        trust = inner
    else:
        solid = solidify(shrink(mask, 5) & ~like)
        deep = depth(solid)
        trust = (deep > st.core) & (~like | (deep > 2 * st.core))
    alpha = spread = None
    for n in range(st.passes + patchy):
        unknown = ~trust & ~far
        guess, spread = estimate(rgb, plate, sigma, unknown, trust, deep, st)
        guess[trust] = 1
        weight = np.where(unknown, st.data * .01 / np.maximum(spread, 1e-5), 100).astype(F)
        alpha = solve(rgb - plate, guess, weight, guess, unknown, st.eps, st.steps)
        if n == st.passes + patchy - 1:
            break
        mean = box(alpha, 1)
        deep = depth(solidify(mean > .6))
        trust = shrink(mean > .95, 2) & (deep > 2)
        if patchy:
            plate, sigma = patch(rgb, far | shrink(box(alpha, 2) < .03, 1), noise, st)
    return alpha, spread, plate


def patch(rgb, known, noise, st):
    """看得见的地方就用原样，看不见的由周围补，并按周围底纹的起伏估计补得有多不准。"""
    k = known.astype(F)
    plate = fill(rgb, k)
    plate[known] = rgb[known]
    near = box(k, 12)
    rough_ = np.sqrt(np.maximum(box(((rgb - box(rgb * k[..., None], 12) / np.maximum(near, .02)[..., None]) ** 2).mean(2) * k, 12) / np.maximum(near, .02), 0))
    rough_ = fill(rough_[..., None], (near > .05).astype(F))[..., 0]
    s = np.where(known, max(noise, st.quiet), np.maximum(rough_, max(noise, st.quiet)))
    return plate, s.astype(F)


def key(rgb, plate, noise, mask, st, low=2.5, high=.16):
    """纯色基线：按与底色的距离给一段线性过渡，再做同样的去溢色。只适合毛色与底色差得远的画面。"""
    d = np.sqrt(((rgb - plate) ** 2).sum(2))
    lo = low * max(noise, st.quiet) + .01
    a = np.clip((d - lo) / (high - lo), 0, 1)
    a = np.where(shrink(mask, 14), 1, a) * grow(mask, st.reach)
    return a.astype(F), np.full(a.shape, .01, F), plate
