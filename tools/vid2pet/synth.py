"""用已有的透明帧合成带背景的测试视频，同时留下真值。真值只给检查用，转换流程读不到它。"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import canvas, media
from .imgops import F, blur, fill

SIZE = (1920, 1080)
PLACE = canvas.Place(3.55, 221.3, 28.7)        # 故意不是整数倍、也不居中
BACKDROPS = {'gray': (150, 152, 154), 'light': (238, 234, 227), 'green': (70, 170, 90), 'blue': (72, 118, 190), 'dark': (46, 48, 52)}


def backdrop(kind, size=SIZE, seed=7):
    """底图，float RGB。texture 是固定不动的布纹加木色斑块，其余是带轻微明暗的纯色。"""
    w, h = size
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(F)
    shade = 1 + .018 * ((x / w - .4) ** 2 + (y / h - .3) ** 2) - .01 * (y / h)
    if kind != 'texture':
        return np.clip(np.array(BACKDROPS[kind], F) / 255 * shade[..., None], 0, 1)
    fine = blur(rng.normal(0, 1, (h, w)).astype(F), 1.6)
    mid = blur(rng.normal(0, 1, (h, w)).astype(F), 9)
    wide = blur(rng.normal(0, 1, (h, w)).astype(F), 45)
    weave = np.sin(x * .42) * .5 + np.sin(y * .38) * .5
    v = .045 * fine / fine.std() + .04 * mid / mid.std() + .05 * wide / wide.std() + .02 * weave
    tint = np.array([.60, .55, .48], F) + v[..., None] * np.array([1, .95, .85], F)
    return np.clip(tint * shade[..., None], 0, 1)


def strands(alpha, count, floor, seed=11):
    """沿轮廓长出的细毛，只画 alpha。每根两头细、略弯，宽 0.8 到 2 个视频像素。"""
    h, w = alpha.shape
    rng = np.random.default_rng(seed)
    soft = blur(alpha, 6)
    gy, gx = np.gradient(soft)
    ys, xs = np.nonzero((soft > .35) & (soft < .65) & (np.arange(h)[:, None] < floor - 30))
    out = np.zeros_like(alpha)
    for i in rng.choice(len(ys), count):
        n = np.hypot(gx[ys[i], xs[i]], gy[ys[i], xs[i]]) + 1e-6
        turn = np.arctan2(-gy[ys[i], xs[i]], -gx[ys[i], xs[i]]) + rng.normal(0, .55)
        if n < 1e-5:
            continue
        bend, length, wide, top = rng.normal(0, .012), rng.uniform(18, 58), rng.uniform(.8, 2.0), rng.uniform(.45, .95)
        t = np.arange(-8, length, .35)
        a = turn + bend * np.maximum(t, 0)
        px = xs[i] + np.cumsum(np.cos(a)) * .35 - 8 * np.cos(turn)
        py = ys[i] + np.cumsum(np.sin(a)) * .35 - 8 * np.sin(turn)
        fade = top * np.clip(1 - np.maximum(t, 0) / length, 0, 1) ** .7
        width = wide * np.clip(1 - .6 * np.maximum(t, 0) / length, .4, 1)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                cy, cx = np.floor(py).astype(int) + dy, np.floor(px).astype(int) + dx
                ok = (cy >= 0) & (cy < h) & (cx >= 0) & (cx < w)
                d = np.hypot(cy + .5 - py, cx + .5 - px)
                v = fade * np.clip(width / 2 + .5 - d, 0, 1)
                np.maximum.at(out, (cy[ok], cx[ok]), v[ok])
    return out


def make(pack, view, action, out, kind='gray', crf=18, noise=1.2, drift=True, hairs=0, shadow=False, hold=420, seed=3, lossless=False,
         size=SIZE, place=PLACE):
    """合成一段视频。out 里得到 clip.mp4 和 truth/（每个视频帧的 alpha、每个动作帧的原图序号）。"""
    pack, out = Path(pack), Path(out)
    if out.exists():
        raise SystemExit(f'{out} 已存在，换一个新目录')
    home = pack / view
    manifest = json.loads((home / 'pet.json').read_text(encoding='utf-8-sig'))
    clip = manifest['actions'][action]['frames']
    rng = np.random.default_rng(seed)
    art = [canvas.premultiplied(np.asarray(Image.open(home / f['file']).convert('RGBA'))) for f in clip]
    # 动作前后各停一会儿，再把时间切成长短不一的视频帧
    edges = np.cumsum([0, hold] + [f['ms'] for f in clip] + [hold])
    gaps = []
    while sum(gaps) < edges[-1] - 20:
        gaps.append(float(rng.choice([33.333, 41.667, 33.333, 25.0, 50.0, 29.17])))
    starts = np.cumsum([0] + gaps[:-1])
    which = [int(np.clip(np.searchsorted(edges, t + 1e-6, 'right') - 2, 0, len(clip) - 1)) for t in starts]
    bg = backdrop(kind, size)
    w, h = size
    truth = out / 'truth'
    truth.mkdir(parents=True)
    grown = {}

    def big(i):
        """放大到视频分辨率。同一张动作帧只算一次。"""
        if i not in grown:
            p = np.clip(canvas.resample(art[i], (h, w), 1 / place.scale, -place.left / place.scale, -place.top / place.scale, 'lanczos'), 0, 1)
            if hairs:
                if 'hair' not in grown:                  # 只种一次，否则每张动作帧的细毛都换地方，真值自己就在闪
                    grown['hair'] = strands(p[..., 3], hairs, place.top + manifest['anchor']['y'] * place.scale)
                a = grown['hair']
                tone = fill(p[..., :3] / np.maximum(p[..., 3:], .02), np.where(p[..., 3] > .5, p[..., 3], 0))
                a = a * (1 - p[..., 3])
                p = p + np.dstack([tone * a[..., None], a])
            grown[i] = p
        return grown[i]

    walk = np.cumsum(rng.normal(0, .28, (len(starts), 2)), 0)
    phase = np.linspace(0, 2 * np.pi, len(starts))
    cams = []
    frames = []
    for n, i in enumerate(which):
        cam = canvas.STILL
        if drift and n:
            cam = canvas.Place(1 + .0016 * np.sin(phase[n]), 2.6 * np.sin(phase[n] * .8) + walk[n, 0], 1.7 * (1 - np.cos(phase[n])) + walk[n, 1])
        cams.append(dict(scale=cam.scale, left=cam.left, top=cam.top))
        p, b = big(i), bg
        if shadow:
            foot = canvas.resample(blur(big(0)[..., 3], 18), (h, w), 1, 0, -26, 'linear')
            y = np.arange(h, dtype=F)[:, None]
            floor = place.top + manifest['anchor']['y'] * place.scale
            b = b * (1 - .38 * foot * np.exp(-((y - floor) / 46) ** 2))[..., None]
        if cam != canvas.STILL:
            back = (1 / cam.scale, -cam.left / cam.scale, -cam.top / cam.scale)
            p = np.clip(canvas.resample(p, (h, w), *back, 'cubic'), 0, 1)
            b = canvas.resample(np.pad(b, ((16, 16), (16, 16), (0, 0)), mode='edge'), (h, w), back[0], back[1] + 16, back[2] + 16, 'cubic')
        full = canvas.over(p, b) + rng.normal(0, noise / 255, (h, w, 3)).astype(F)
        frames.append(np.round(np.clip(full, 0, 1) * 255).astype(np.uint8))
        Image.fromarray(np.round(np.clip(p[..., 3], 0, 1) * 255).astype(np.uint8)).save(truth / f'{n:04}.png')
    media.encode(out / 'clip.mp4', frames, gaps, crf=crf, lossless=lossless)
    if kind == 'texture':                      # 相当于猫走开之后拍的一张空背景，转换时可以选用
        Image.fromarray(np.round(np.clip(bg, 0, 1) * 255).astype(np.uint8)).save(out / 'plate.png')
    info = dict(kind=kind, view=view, action=action, crf=crf, noise=noise, hairs=hairs, shadow=shadow, seed=seed, size=size,
                place=dict(scale=place.scale, left=place.left, top=place.top), which=which, start_ms=[round(float(t), 3) for t in starts], cameras=cams,
                action_ms=[int(edges[1]), int(edges[-2])], files=[f['file'] for f in clip])
    (truth / 'truth.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
    return out / 'clip.mp4'
