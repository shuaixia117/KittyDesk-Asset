"""检查成品。不需要真值的检查对任何视频都跑；有真值的合成视频再多比一遍边缘和细毛。"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import canvas, media
from .imgops import F, blur, box, fill, gradient, gray, grow

BACKS = {'black': (0, 0, 0), 'white': (255, 255, 255), 'gray': (128, 128, 128), 'checker': None, 'vivid': (255, 0, 170)}

# 上限的来历写在 docs/video-to-pet.md。前几项对照原版动作，后几项来自合成视频实测。
LIMITS = dict(ground_px=1.0, foot_px=1.0, start_rest=1.5, end_rest=1.5, start_end=1.5, flicker=5.0, spill=.12, tint=1.0, tint_spot=10.0, feature=3.0, clipped=0, empty=0, leaks=0)
TRUTH_LIMITS = dict(edge_mae=12.0, hair=.80, haze=3.0, back_diff=6.0, shake_vs_truth=4.0)


def backing(name, h, w):
    if name != 'checker':
        return np.broadcast_to(np.array(BACKS[name], F) / 255, (h, w, 3))
    y, x = np.mgrid[0:h, 0:w]
    v = np.where((y // 8 + x // 8) % 2, .8, .5).astype(F)
    return np.repeat(v[..., None], 3, 2)


def read(path):
    with Image.open(path) as im:
        if im.mode != 'RGBA' or im.format != 'PNG':
            raise SystemExit(f'{Path(path).name} 不是 RGBA PNG')
        return np.asarray(im)


def mad(a, b):
    """预乘后四个通道的平均差，0 到 255。与 tools/blink.py 的口径相同。"""
    return float(np.abs(canvas.premultiplied(a) - canvas.premultiplied(b)).mean() * 255)


def band(alpha, r):
    return grow((alpha > .01) & (alpha < .99), r)


# ---- 不需要真值 ----

def blind(frames, rest, anchor, back=None):
    """frames、rest 都是 uint8 RGBA。back 是源视频的底色，用来查溢色。"""
    p = [canvas.premultiplied(f) for f in frames]
    a = [q[..., 3] for q in p]
    h, w = a[0].shape
    r = dict(frames=len(frames))
    r['empty'] = [n for n, x in enumerate(a) if x.max() < .5]
    r['clipped'] = [n for n, x in enumerate(a) if max(x[0].max(), x[-1].max(), x[:, 0].max(), x[:, -1].max()) > 4 / 255]
    r['leaks'] = int(sum(((f[..., 3] == 0) & (f[..., :3].max(2) > 0)).sum() for f in frames))
    ground = [float(_foot(x)) for x in a]
    r['ground_line'] = [round(g, 2) for g in ground]
    r['ground_px'] = round(max(ground) - min(ground), 3)
    y0 = int(min(ground)) - 14
    level = [q[y0:y0 + 12] for q in p]
    step = [_slip(level[0], q) for q in level]
    r['foot_px'] = round(max(abs(s) for s in step), 3)
    r['ground_to_anchor'] = round(float(np.median(ground)) - anchor['y'], 2)
    r['start_rest'], r['end_rest'], r['start_end'] = (round(mad(x, y), 3) for x, y in ((frames[0], rest), (frames[-1], rest), (frames[0], frames[-1])))
    v = _feature(p[0], p[-1], canvas.premultiplied(rest))
    if v is not None:
        r['feature'] = round(v, 3)
    step = [mad(x, y) for x, y in zip(frames, frames[1:])] or [0.0]
    r['step'] = [round(s, 3) for s in step]
    r['step_max'], r['step_worst'] = round(max(step), 3), int(np.argmax(step)) + 1
    shake = []
    for q, s in zip(p, p[1:]):
        still = np.abs(blur(q[..., :3] - s[..., :3], 1.5)).max(2) < 6 / 255      # 颜色没怎么变的地方，毛边也不该变
        edge = band(q[..., 3], 1) & still
        shake.append(float(np.abs(q[..., 3] - s[..., 3])[edge].mean() * 255) if edge.any() else 0.0)
    shake = shake or [0.0]
    r['flicker'], r['flicker_worst'] = round(float(np.mean(shake)), 3), int(np.argmax(shake)) + 1
    if back is not None:
        own = _spill(canvas.premultiplied(rest), np.array(back, F))        # 毛色本来就有深浅，原图自己也不是 0，扣掉
        v = [max(_spill(q, np.array(back, F)) - own, 0.0) for q in p]
        r['spill'], r['spill_worst'] = round(float(np.mean(v)), 4), int(np.argmax(v))
        v = _tint(p, canvas.premultiplied(rest), np.array(back, F))
        if v:
            r['tint'], r['tint_worst'] = round(float(np.mean([m for m, _ in v])), 3), int(np.argmax([m for m, _ in v]))
            r['tint_spot'] = round(max(x for _, x in v), 2)
    dark = [int(((f[..., 3] > 25) & (f[..., :3].max(2) < 6)).sum()) for f in frames]
    r['near_black'] = max(dark)
    return r


def _foot(a):
    """着地线：从下往上，第一行有足够多不透明像素的位置，按覆盖率插值。"""
    n = (a > .5).sum(1)
    y = np.nonzero(n >= 6)[0][-1]
    return y + 1


def _slip(a, b):
    """贴地一条左右错开多少像素。"""
    best = []
    span = np.arange(-3, 3.01, .25)
    x = np.arange(a.shape[1])
    for s in span:
        moved = np.stack([np.interp(x + s, x, b[..., c].mean(0)) for c in range(4)], -1)
        best.append(float(((a.mean(0) - moved) ** 2).sum()))
    return float(span[int(np.argmin(best))])


def _spill(p, back):
    """半透明毛边里还剩多少底色：0 是没有，1 是整个都是底色。"""
    a = p[..., 3]
    solid = np.where(a > .97, 1, 0).astype(F)
    near = blur(solid, 3)
    tone = blur(p[..., :3] * solid[..., None], 3) / np.maximum(near, .02)[..., None]
    at = (a > .15) & (a < .85) & (near > .05)
    if not at.any():
        return 0.0
    c = p[..., :3][at] / a[at][:, None]
    d = back - tone[at]
    dd = (d * d).sum(1)
    ok = dd > .02
    if not ok.any():
        return 0.0
    v = ((c - tone[at]) * d).sum(1)[ok] / dd[ok]
    return float(np.clip(np.mean(v), 0, 1))


def _chroma(p):
    c = p[..., :3] / np.maximum(p[..., 3:], .02)
    return c - gray(c)[..., None]


def _feature(first, last, rest):
    """首尾两张里，眼睛和鼻子这些颜色鲜明的地方与静息姿态的色度差，0 到 255，取大的。"""
    c = _chroma(rest)
    hot = (np.linalg.norm(c, axis=-1) > .12) & (rest[..., 3] > .9)
    if hot.sum() < 20:
        return None
    return max(float(np.linalg.norm(_chroma(p) - c, axis=-1)[hot].mean() * 255) for p in (first, last))


def _tint(frames, rest, back, deep=14):
    """毛色偏向底色色相或它的反色多少，0 到 255。拿静息姿态同一圈毛的颜色范围作准。底色没有色相时不查。

    上面的溢色只看半透明的边；半透明的毛被当成实的、底色混在里面时，要靠这一项。
    每张给两个数：整圈平均，和最重的一小块（约 5 像素见方）。小块的色斑在平均里看不出来。"""
    d = back - gray(back[None])[0]
    if np.linalg.norm(d) < .12:
        return []
    d = d / np.linalg.norm(d)

    def look(p):
        a = p[..., 3]
        ring = (a > .3) & grow(a < .02, deep)
        return _chroma(p) @ d, np.where(ring, a, 0)
    t, a = look(rest)
    low, high = np.percentile(t[a > 0], (2, 98))
    skip = grow((a > 0) & (np.maximum(t - high, low - t) > .04), 6)          # 原图在这里就不是毛色，比如侧面的鼻子
    out = []
    for p in frames:
        t, a = look(p)
        a = np.where(skip, 0, a)
        over = np.maximum(np.maximum(t - high, low - t), 0) * a * 255
        out.append((float(over.sum() / a.sum()), float(box(over, 2).max())))
    return out


def judge(r, limits):
    out = {}
    for k, top in limits.items():
        if k not in r:
            continue
        v = len(r[k]) if isinstance(r[k], list) else r[k]
        out[k] = dict(value=v, limit=top, ok=bool(v >= top if k == 'hair' else v <= top))
    return out


# ---- 与真值比 ----

def thin(t, r=4):
    """细毛：原图减去把细东西抹掉之后的样子。"""
    im = Image.fromarray(np.round(t * 255).astype(np.uint8))
    k = 2 * r + 1
    return np.clip(t - np.asarray(im.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))).astype(F) / 255, 0, 1)


def edge_error(a, t):
    """视频分辨率下的 alpha 误差，只在毛边一圈里算。"""
    b = band(t, 6)
    d = a - t
    g = np.abs(np.hypot(*gradient(blur(a, 1.4))) - np.hypot(*gradient(blur(t, 1.4))))
    k = thin(t)
    clear = (t < .004) & grow(t > .02, 24)
    return dict(edge_mae=float(np.abs(d[b]).mean() * 255), edge_rmse=float(np.sqrt((d[b] ** 2).mean()) * 255), edge_bias=float(d[b].mean() * 255), sad=float(np.abs(d).sum() / 1000),
                edge_grad=float(g[b].mean() * 1000), hair=float((np.minimum(a, t) * k).sum() / max((t * k).sum(), 1e-6)), haze=float(a[clear].mean() * 255))


def against_truth(out, truth, pack, report):
    """逐张比对。原版透明帧只有没加额外细毛时才可比，这时再算多种底色上的合成差。"""
    out, truth = Path(out), Path(truth)
    info = json.loads((truth / 'truth.json').read_text(encoding='utf-8'))
    home = Path(pack) / info['view']
    p = report['place']
    w, h = report['canvas']
    rows = []
    for n, i in enumerate(report['picks']):
        t = np.asarray(Image.open(truth / f'{i:04}.png')).astype(F) / 255
        a = np.asarray(Image.open(out / 'alpha' / f'{n:04}.png')).astype(F) / 255
        row = dict(frame=n, source=i, **edge_error(a, t))
        q = canvas.Place(p['scale'], p['left'], p['top']).then(canvas.Place(**info['cameras'][i]))
        best = np.clip(canvas.resample(t, (h, w), q.scale, q.left, q.top, report['kernel']), 0, 1)
        mine = canvas.premultiplied(read(out / 'aligned' / f'{n:04}.png'))
        b = band(best, 1)
        row['canvas_mae'] = float(np.abs(mine[..., 3] - best)[b].mean() * 255)
        if not info['hairs']:
            art = canvas.premultiplied(read(home / info['files'][info['which'][i]]))
            row['canvas_mae_vs_art'] = float(np.abs(mine[..., 3] - art[..., 3])[b].mean() * 255)
            row['resample_floor'] = float(np.abs(best - art[..., 3])[b].mean() * 255)
            for k in BACKS:
                g = backing(k, h, w)
                d = np.abs(canvas.over(mine, g) - canvas.over(art, g)).mean(2) * 255
                row['back_' + k] = float(d[b].mean())
            row['back_diff'] = float(np.mean([row['back_' + k] for k in BACKS]))
        if n:
            b |= last[2]
            row['shake_vs_truth'] = float(np.abs((mine[..., 3] - last[0]) - (best - last[1]))[b].mean() * 255)
        last = (mine[..., 3], best, band(best, 1))
        rows.append(row)
    rows[0]['shake_vs_truth'] = 0.0
    keys = [k for k in rows[0] if k not in ('frame', 'source')]
    total = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}
    total['worst_frame'] = int(np.argmax([r['edge_mae'] for r in rows]))
    total['worst_edge_mae'] = round(max(r['edge_mae'] for r in rows), 3)
    return total, rows


def picture(truth, pack, report):
    """真值画面：真值 alpha 缩到画布，颜色取原版透明帧。加过细毛的片子没有现成原图可比，用它代替。"""
    truth = Path(truth)
    info = json.loads((truth / 'truth.json').read_text(encoding='utf-8'))
    p, (w, h) = report['place'], report['canvas']
    out = []
    for i in report['picks']:
        art = canvas.premultiplied(read(Path(pack) / info['view'] / info['files'][info['which'][i]]))
        if info['hairs']:
            t = np.asarray(Image.open(truth / f'{i:04}.png')).astype(F) / 255
            q = canvas.Place(p['scale'], p['left'], p['top']).then(canvas.Place(**info['cameras'][i]))
            tone = fill(art[..., :3] / np.maximum(art[..., 3:], .02), np.where(art[..., 3] > .5, art[..., 3], 0))
            a = np.clip(canvas.resample(t, (h, w), q.scale, q.left, q.top), 0, 1)
            art = np.dstack([tone * a[..., None], a])
        out.append(canvas.pack(art))
    return out


def table(path, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})


# ---- 给人看的 ----

def closeups(path, columns, spots, zoom=6):
    """columns：[(名字, RGBA)]。每个部位一行，深浅灰棋盘彩五种底各一组。"""
    names = [n for n, _ in columns]
    rows = []
    for (x, y, w, h) in spots.values():
        line = []
        for b in BACKS:
            for _, f in columns:
                v = canvas.over(canvas.premultiplied(f), backing(b, *f.shape[:2]))[y:y + h, x:x + w]
                im = Image.fromarray(np.round(np.clip(v, 0, 1) * 255).astype(np.uint8)).resize((w * zoom, h * zoom), Image.NEAREST)
                line.append(np.asarray(im))
        top = max(q.shape[0] for q in line)
        rows.append(np.concatenate([np.pad(q, ((0, top - q.shape[0]), (0, 4), (0, 0)), constant_values=90) for q in line], 1))
    wide = max(r.shape[1] for r in rows)
    sheet = np.concatenate([np.pad(r, ((0, 4), (0, wide - r.shape[1]), (0, 0)), constant_values=90) for r in rows], 0)
    im = Image.fromarray(np.pad(sheet, ((16, 0), (0, 0), (0, 0)), constant_values=30))
    d = ImageDraw.Draw(im)
    x = 0
    w = next(iter(spots.values()))[2] * zoom + 4
    for b in BACKS:
        for n in names:
            d.text((x + 3, 2), f'{b} / {n}', fill=(230, 230, 230))
            x += w
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    im.save(path, optimize=True)


def compare_video(path, columns, durations, zoom=2, loops=3):
    """五种底色排成一行，每个版本一行，连着放几遍。"""
    n = max(len(f) for _, f in columns)
    pics = []
    for i in range(n):
        lines = []
        for name, f in columns:
            a = f[min(i, len(f) - 1)]
            p = canvas.premultiplied(a)
            row = [canvas.over(p, backing(b, *a.shape[:2])) for b in BACKS]
            v = np.round(np.clip(np.concatenate(row, 1), 0, 1) * 255).astype(np.uint8)
            im = Image.fromarray(v).resize((v.shape[1] * zoom // 2 * 2, v.shape[0] * zoom // 2 * 2), Image.BICUBIC)
            ImageDraw.Draw(im).text((6, 4), f'{name}  {i:02}', fill=(90, 160, 90))
            lines.append(np.asarray(im))
        pics.append(np.concatenate(lines, 0))
    d = list(durations) + [62] * (n - len(durations))
    d[-1] = 600
    media.encode(path, [q for _ in range(loops) for q in pics], d * loops, crf=20)
