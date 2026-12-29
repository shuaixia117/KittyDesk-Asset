"""从整段视频里挑一次完整的动作，再按时间戳取出每一帧。"""
import numpy as np


def rms(a, b, region):
    d = (a - b)[region]
    return float(np.sqrt((d * d).mean())) * 255


def choose(thumbs, region, pts, rest=None, lead=4, returns=True):
    """thumbs 是扣掉镜头漂移、缩到画布大小的灰度图。返回入点、出点的帧号和挑选依据。

    入点取动起来之前，出点取回到原样之后，在附近几帧里找首尾最接近、也最像静息姿态的一对。"""
    t = np.stack(thumbs)
    base = np.median(t[:3], 0)
    e = np.array([rms(x, base, region) for x in t])
    peak = int(e.argmax())
    floor = float(np.median(np.sort(e)[: max(3, len(e) // 5)]))
    if e[peak] < max(3 * floor, .4):
        raise SystemExit('整段几乎没有动作，检查源视频')
    level = floor + .12 * (e[peak] - floor)
    a = peak
    while a > 0 and e[a - 1] > level:
        a -= 1
    b = peak
    while b < len(e) - 1 and e[b + 1] > level:
        b += 1
    if a == 0 or (returns and b == len(e) - 1):
        raise SystemExit('动作没有完整的开头或没有回到原来的姿势，换一段或手工指定 segment')
    best = None
    for i in range(max(0, a - lead), a):
        for j in range(b + 1, min(len(e), b + 1 + lead)) if returns else [len(e) - 1]:
            cost = rms(t[i], t[j], region) if returns else 0
            if rest is not None:
                cost += .5 * (rms(t[i], rest, region) + (rms(t[j], rest, region) if returns else 0))
            cost += .02 * floor * ((a - i) + (j - b))
            if best is None or cost < best[0]:
                best = (cost, i, j)
    _, i, j = best
    return i, j, dict(motion=[round(x, 3) for x in e.tolist()], peak=peak, floor=round(floor, 3), level=round(level, 3), start_end_rms=round(rms(t[i], t[j], region), 3),
                      start_rest_rms=None if rest is None else round(rms(t[i], rest, region), 3), end_rest_rms=None if rest is None else round(rms(t[j], rest, region), 3))


def pick(pts, first, last, fps):
    """从 first 到 last，每隔 1/fps 秒取当时正显示着的那一帧。变帧率也按真实时间走。"""
    count = max(2, int(round((pts[last] - pts[first]) * fps / 1000)) + 1)
    at = pts[first] + np.arange(count) * 1000 / fps
    i = np.searchsorted(np.asarray(pts), at + .5, 'right') - 1
    i[-1] = last
    return [int(np.clip(k, first, last)) for k in i]
