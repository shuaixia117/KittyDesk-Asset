"""绿幕、蓝幕的真实视频。合成视频里没有的三件事在这里处理：地上的接触阴影、底色反到毛上的光、离身体很远的胡须。

底色的色相很重，毛没有这种色相，所以一个像素有多偏底色（已除以亮度）几乎就说明了透着多少背景，影子再深也一样。
先用它定出一定是猫的部分，紧贴毛边；剩下的一圈再逐像素估计。
"""
from dataclasses import dataclass

import numpy as np

from . import matte
from .imgops import F, blur, box, fill, fill_holes, gray, grow, label, largest, shrink


def hue(rgb, known, least=.12):
    """背景的色相方向。灰、白、黑没有，返回 None。"""
    c = rgb[known].mean(0)
    c = c - gray(c[None])[0]
    n = np.linalg.norm(c)
    return None if n < least else (c / n).astype(F)


def tinge(rgb, along):
    """每个像素有多偏向底色的色相，已除以亮度：影子和暗带再深，这个数也和亮处差不多。"""
    lum = gray(rgb)
    return ((rgb - lum[..., None]) @ along) / np.maximum(lum, .06)


def rows(rgb, known, s=4):
    """背景的明暗常常一行一行地变（墙面、墙脚、地面）。每行用两边看得见的部分拟合一条直线，再沿竖直方向稍微抹平。"""
    h, w = known.shape
    x = (np.arange(w, dtype=F) / w - .5)
    k = known.astype(F)
    n, sx, sxx = k.sum(1) + 1e-3, k @ x, k @ (x * x) + 1e-3
    sy, sxy = np.einsum('hw,hwc->hc', k, rgb), np.einsum('hw,hwc,w->hc', k, rgb, x)
    smooth = lambda v: blur(np.repeat(v.reshape(h, 1, -1), 3, 1).astype(F), s)[:, 1]
    n, sx, sxx, sy, sxy = smooth(n)[:, 0], smooth(sx)[:, 0], smooth(sxx)[:, 0], smooth(sy), smooth(sxy)
    det = np.maximum(n * sxx - sx * sx, 1e-3)
    b = (n[:, None] * sxy - sx[:, None] * sy) / det[:, None]
    a = (sy - b * sx[:, None]) / n[:, None]
    return np.clip(a[:, None] + b[:, None] * x[None, :, None], 0, 1).astype(F)


def by_hue(rgb, ring, along, st):
    """底色有色相时的粗蒙版和底图。猫身上没有大片同色相的毛，眼睛即使同色也在身体里面，填洞就补回来。

    返回的第四项是影子和背景一直能认到哪里：离毛多近都算，用来把脚边的影子还原进底图。"""
    u = tinge(rgb, along)
    mask = fill_holes(largest(shrink(grow(box(u, 1) < .5 * np.median(u[ring]), 2), 2)))
    # 细胡须压过的地方，色相比周围淡一点；不把它们算进背景，否则底图里会多一根胡须，抠出来反而断了
    line = grow((u < .92 * blur(u, 6)) & grow(mask, 80), 2)
    far = ~grow(mask, st.reach) & ~line
    plate = matte.shaded(rgb, rows(rgb, far), far)
    for _ in range(2):
        same = box(u, 1) / np.maximum(tinge(plate, along), .05)
        clear = shrink((same > .93) & ~mask, 1) & ~line
        plate = matte.shaded(rgb, rows(rgb, far), far, clear & ~far)
    left = (rgb - plate)[far]
    sigma = float(np.median(np.abs(left)) * 1.4826)
    return mask, plate, sigma, clear & ~far


@dataclass
class Scene:
    """一段视频共用：底色色相，和毛在这个色相上的正常上限。"""
    along: np.ndarray
    high: float


def scene(rgb, plate, mask, along, deep):
    """毛色上限取身体深处。眼睛可能与底色同色，所以用中位数附近的范围，不用最大值。"""
    core = shrink(mask, deep)
    c = rgb[core]
    t = (c - gray(c)[:, None]) @ along
    m = np.median(t)
    return Scene(along, float(np.percentile(t[t < m + 4 * np.median(np.abs(t - m)) + .01], 90)))


def relative(rgb, plate, along, r=1):
    """偏底色的程度：1 与背景一样，0 或负数完全没有。"""
    return box(tinge(rgb, along), r) / np.maximum(tinge(plate, along), .05)


def regions(rgb, plate, mask, along, st, far_hair=60):
    """一定是猫、看不清、可以有影子的三块。"""
    u = relative(rgb, plate, along)
    inner = (u < .05) & (relative(rgb, plate, along, 0) < .08) & mask
    solid = grow(shrink(inner, 2), 2) & inner | shrink(mask, 30)            # 毛丝太细，不当作实的；身体深处连眼睛都算
    solid = shrink(fill_holes(solid & mask), 1) | shrink(mask, 30)
    # 与身体连着的淡色都算可能有毛，远处的胡须也在内
    hint = ((relative(rgb, plate, along, 0) < .9) & (u < .96) | mask) & grow(mask, far_hair)
    ids, area = label(grow(hint, 1))
    own = np.unique(ids[mask & (ids > 0)])
    hair = np.isin(ids, own[own > 0]) & hint
    unknown = (grow(mask, st.reach) | grow(hair, 3)) & ~solid
    # 身体底下那一圈：上面有猫、下面没有，地面可能被压暗。往里让三个像素，边界取软的
    d = round(st.reach * 1.2)
    above, below = np.zeros_like(mask), np.zeros_like(mask)
    for k in range(1, d + 1):
        above[k:] |= mask[:-k]
        below[:-k] |= mask[k:]
    under = above & ~below & ~mask
    under[:-3] |= under[3:]
    return solid, unknown, np.clip(blur(grow(under, 1).astype(F), 2.5), 0, 1)


def shade(plate, rgb, under):
    """允许底图在 under 里按比例变暗，取刚好解释得通的那一档。"""
    g = (rgb * plate).sum(2) / np.maximum((plate * plate).sum(2), 1e-4)
    return (1 + (np.clip(g, .1, 1.05) - 1) * under).astype(F)


def estimate(rgb, plate, sigma, unknown, under, solid, st, cell=8, span=4):
    """逐像素的 α。与 matte.estimate 相同的思路，只多一个未知数：地面被压暗到几成。"""
    y, x = np.nonzero(unknown)
    i, b, low = rgb[y, x], plate[y, x], under[y, x]
    s2 = sigma ** 2
    tones = matte.candidates(rgb, shrink(solid, 1), cell)
    gh, gw = tones.shape[1:3]
    cy, cx = y // cell, x // cell
    bb = np.maximum((b * b).sum(1), 1e-4)
    ib = (i * b).sum(1)
    wide = 2 * (span * cell * .35) ** 2
    dark = 12.0                                                            # 压得越暗越要有理由，否则深色的尾巴会被当成影子

    price = 40 * (1 - low)
    zero, one = np.zeros(len(y), F), np.ones(len(y), F)
    g = np.clip(ib / bb, .1, 1.05)
    parts = [(((i - b) ** 2).sum(1) / (6 * s2) - st.empty, zero, one),
             (((i - g[:, None] * b) ** 2).sum(1) / (6 * s2) + dark * (1 - g) ** 2 + price - st.empty, zero, one)]
    best = np.minimum(parts[0][0], parts[1][0])
    seen = np.zeros(len(y), bool)
    for dy in range(-span, span + 1):
        for dx in range(-span, span + 1):
            yy, xx = cy + dy, cx + dx
            ok = (yy >= 0) & (yy < gh) & (xx >= 0) & (xx < gw)
            yy, xx = np.clip(yy, 0, gh - 1), np.clip(xx, 0, gw - 1)
            far = (((yy + .5) * cell - y) ** 2 + ((xx + .5) * cell - x) ** 2) / wide
            for k in range(3):
                f = tones[k, yy, xx]
                good = ok & np.isfinite(f[:, 0])
                f = np.nan_to_num(f)
                d = f - b
                dd = np.maximum((d * d).sum(1), 1e-6)
                a = np.clip(((i - b) * d).sum(1) / dd, 0, 1)
                seen |= good

                def add(a, g, more):
                    nonlocal best
                    e = ((i - a[:, None] * f - ((1 - a) * g)[:, None] * b) ** 2).sum(1)
                    cost = np.where(good, e / (6 * s2 + st.shades * a * a) + far + more, 1e9).astype(F)
                    best = np.minimum(best, cost)
                    parts.append((cost, a.astype(F), dd))
                add(a, one, 0)
                # 地面可以变暗时再解一次：I = αF + βB，β 可以比 1-α 小
                ff, fb, fi = np.maximum((f * f).sum(1), 1e-4), (f * b).sum(1), (f * i).sum(1)
                a = np.clip((fi * bb - ib * fb) / np.maximum(ff * bb - fb * fb, 1e-5), 0, 1)
                g = np.clip((ib - a * fb) / bb, 0, 1.05 * (1 - a)) / np.maximum(1 - a, .02)
                add(a, g, price + dark * (1 - a) * np.clip(1 - g, 0, 1) ** 2)
    total, mean, square = np.full(len(y), 1e-20, F), np.zeros(len(y), F), np.zeros(len(y), F)
    for n, (cost, a, dd) in enumerate(parts):
        w = np.exp(-np.minimum(cost - best, 60)) * (1 if n > 1 else 6)
        total += w
        mean += w * a
        square += w * (a * a + s2 / dd)
    mean /= total
    var = np.maximum(square / total - mean * mean, 1e-5)
    alpha, spread = np.zeros(unknown.shape, F), np.zeros(unknown.shape, F)
    alpha[y, x] = np.where(seen, mean, 0)
    spread[y, x] = np.where(seen, np.minimum(var * (1 + np.clip(best, 0, 20) * .15), .25), .01)
    far = ~seen | (best > 8)
    if cell < 20 and far.any():                                            # 离身体远的胡须和毛尖，旁边没有毛色或都解释不通，到更远处去找
        rest = np.zeros_like(unknown)
        rest[y[far], x[far]] = True
        a, v = estimate(rgb, plate, sigma, rest, under, solid, st, cell=24)
        alpha[rest], spread[rest] = a[rest], v[rest]
    return alpha, spread


def fur(rgb, plate, sigma, mask, sc, st):
    """返回 alpha、不确定程度、按影子压暗过的底图，和一定是猫的部分。"""
    solid, unknown, under = regions(rgb, plate, mask, sc.along, st)
    guess, spread = estimate(rgb, plate, sigma, unknown, under, solid, st)
    guess[solid] = 1
    weight = np.where(unknown, st.data * .01 / np.maximum(spread, 1e-5), 100).astype(F)
    alpha = matte.solve(rgb - plate, guess, weight, guess, unknown, st.eps, st.steps)
    # 身体边上的背景常常略暗，会被当成一层很淡的黑毛。没有毛丝结构的淡雾去掉，有结构的留着
    wide = blur(alpha, 3)
    crisp = np.abs(alpha - wide)
    dim = np.clip((.35 - gray(tone(rgb, solid))) / .15, 0, 1)
    fog = np.clip((.2 - wide) / .1, 0, 1) * (1 - np.clip((crisp - .006) / .02, 0, 1)) * np.maximum(dim, .35)
    # 地上的影子发灰，留下的残迹更重一些；毛再细也连着身体，断开的一片片不是毛
    ids, _ = label(alpha > .1)
    own = np.unique(ids[solid])
    loose = ~grow(np.isin(ids, own[own > 0]), 3)
    ground = np.maximum(np.clip((.3 - wide) / .12, 0, 1) * (1 - np.clip((crisp - .02) / .03, 0, 1)), loose)
    fog = np.maximum(fog, ground * np.clip(under * 2, 0, 1))
    alpha = alpha * (1 - fog)
    alpha = np.clip(alpha - .05 * np.clip(under * 2, 0, 1) * np.clip((.35 - alpha) / .1, 0, 1), 0, 1)
    alpha = alpha + .07 * np.clip((alpha - .6) / .33, 0, 1)                 # 实毛认到偏底色 5% 为止，接缝处补平，免得有一圈台阶
    alpha = np.clip(alpha, 0, 1)
    return alpha, spread, plate * shade(plate, rgb - alpha[..., None] * tone(rgb, solid), under)[..., None], solid


def tone(rgb, solid, off=1):
    """旁边实毛的颜色，往外铺。off 是离毛边多远才算数。"""
    return fill(rgb, shrink(solid, off).astype(F))


def colour(rgb, plate, alpha, solid, sc, edge=18):
    """去掉底色后的毛色。亮度按透明度还原，色相跟旁边的实毛走：压缩视频的色度只有一半分辨率，毛尖上的色相不可信。

    实毛靠近边缘的地方会映上底色，越近收得越多；身体里面完全不动。"""
    base = tone(rgb, solid, 5)
    raw = np.clip((rgb - (1 - alpha[..., None]) * plate) / np.maximum(alpha, .05)[..., None], 0, 1)
    lb, lr = gray(base), gray(raw)
    lone = np.clip((.3 - blur(alpha, 5)) / .15, 0, 1)                       # 孤零零的胡须：旁边的毛再深，它也是它自己的亮度
    sure = np.maximum(np.clip((alpha - .1) / .5, 0, 1), np.clip((alpha - .05) / .2, 0, 1) * lone)
    lum = lb + (lr - lb) * sure
    lum = np.clip(lum, .45 * lb, np.maximum(lb + .35, .8 * lone))
    k = lum / np.maximum(lb, .05)
    hue_ = (base - lb[..., None]) * np.where(k > 1, 1 / np.maximum(k, 1), np.maximum(k, .3))[..., None]       # 比旁边亮的毛更接近白，不该更艳
    d = matte.depth(solid, edge)
    own = np.clip((d - 1) / 7, 0, 1)                                      # 从实毛的边往里七个像素，逐渐换回自己的色相
    far = (raw - lr[..., None]) @ sc.along
    own_t = (base - lb[..., None]) @ sc.along
    same = np.clip((own_t + .03 - far) / .02, 0, 1)                       # 和旁边的实毛同色相
    pale = np.clip((k - 1.05) / .15, 0, 1) * np.clip((sc.high + .02 - far) / .02, 0, 1)     # 比旁边亮的浅毛；混进底色只会变暗
    fair = np.maximum(same, pale) * np.clip((far - own_t + .07) / .03, 0, 1) * np.clip((alpha - .6) / .3, 0, 1)
    own = np.maximum(own, fair)[..., None]                                # 既没有底色、也没有补过头的，说明自己的色相可信
    c = lum[..., None] + hue_ * (1 - own) + (raw - lr[..., None]) * own
    c = np.where((d >= edge)[..., None], rgb, c)
    t = (c - gray(c)[..., None]) @ sc.along
    near = np.clip(1 - d / edge, 0, 1) * (alpha > 0)
    return np.clip(c - (np.maximum(t - sc.high, 0) * near * .8)[..., None] * sc.along, 0, 1).astype(F)
