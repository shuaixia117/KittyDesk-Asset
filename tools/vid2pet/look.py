"""绿幕、蓝幕实拍或生成的视频 → 新形象的第一份素材。没有旧素材可对位，画布直接取视频里的一块，第一帧就是静息姿态。"""
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PIL import Image

from . import align, canvas, clip, matte, media, screen, temporal
from .canvas import STILL
from .imgops import F, gray, grow, sample, shrink_half
from .pipeline import png, sha, spread_over

G = {}
DEFAULTS = dict(fps=16, overlap=0, temporal=True, settings={})


def settle(cfg, root):
    lost = [k for k in ('video', 'view', 'action', 'parts') if not cfg.get(k)] + [k for k in ('name', 'crop', 'anchor', 'bodyHeight') if not cfg['look'].get(k)]
    if lost:
        raise SystemExit('配置里还缺：' + '、'.join(lost))
    return {**DEFAULTS, **cfg, 'video': str((Path(root) / cfg['video']).resolve())}


def frame(i):
    return G['frames'][i].astype(F) / 255


def one(i):
    rgb, st = frame(i), G['st']
    mask, plate, sigma, _ = screen.by_hue(rgb, G['ring'], G['along'], st)
    sigma = max(matte.noise_level(rgb, ~grow(mask, 40)), sigma, st.quiet)
    if 'scene' not in G:
        return screen.scene(rgb, plate, mask, G['along'], max(6, round(27 * rgb.shape[0] / 724)))
    alpha, spread, plate, solid = screen.fur(rgb, plate, sigma, mask, G['scene'], st)
    return alpha, spread, plate, solid, sigma


def finish(i):
    """一帧成品，预乘 RGBA。"""
    alpha, spread, plate, solid, sigma = G['mattes'][i]
    rgb = frame(i)
    mixed = 0.0
    if G['temporal']:
        near = [(G['mattes'][j][0], frame(j)) for j in (i - 1, i + 1) if j in G['mattes']]
        alpha, k = temporal.steady(alpha, spread, rgb, sigma, near)
        edge = (alpha > .02) & (alpha < .98)
        mixed = float(k[edge].mean())
    c = screen.colour(rgb, plate, alpha, solid, G['scene'])
    x, y, w, h = G['crop']
    out = np.dstack([c * alpha[..., None], alpha])[y:y + h, x:x + w]
    return canvas.premultiplied(canvas.pack(out)), mixed


def motion(a, b):
    """两张图之间的平滑位移，先粗后细，最多十几个像素。只用来把两段动作对齐。"""
    small = lambda p, n: p if n == 0 else small(shrink_half(p[..., None])[..., 0], n - 1)
    flat = lambda p: gray(p[..., :3] + .5 * (1 - p[..., 3:]))
    ga, gb = flat(a), flat(b)
    u = v = None
    for n, r in ((3, 7), (2, 9), (1, 12)):
        x, y = small(ga, n), small(gb, n)
        h, w = x.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(F)
        if u is None:
            u, v = np.zeros((h, w), F), np.zeros((h, w), F)
        else:
            k = 2
            u = k * sample(u, (yy + .5) / k - .5, (xx + .5) / k - .5)
            v = k * sample(v, (yy + .5) / k - .5, (xx + .5) / k - .5)
        du, dv = temporal.flow(x, sample(y, yy + v, xx + u), r)
        u, v = u + du, v + dv
    h, w = ga.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(F)
    return 2 * sample(u, (yy + .5) / 2 - .5, (xx + .5) / 2 - .5), 2 * sample(v, (yy + .5) / 2 - .5, (xx + .5) / 2 - .5)


def blend(a, b, t):
    """把两张图各自挪到中间位置再按比例过渡。t 从 0 到 1。"""
    u, v = motion(a, b)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(F)
    return np.clip((1 - t) * sample(a, yy - t * v, xx - t * u) + t * sample(b, yy + (1 - t) * v, xx + (1 - t) * u), 0, 1)


def timeline(pts, parts, fps, overlap):
    """每张成品来自哪里：(帧,) 或 (前一段的帧, 后一段的帧, 比例)。相邻两段重叠 overlap 张。"""
    out = []
    for n, (t0, t1) in enumerate(parts):
        at = np.arange(t0, t1 + .5, 1000 / fps)
        p = [int(np.clip(np.searchsorted(pts, t + 1000 / fps / 3, 'right') - 1, 0, len(pts) - 1)) for t in at]
        if n == 0 or not overlap:
            out += [(i,) for i in p]
            continue
        if overlap > min(len(p), len(out)):
            raise SystemExit('重叠比片段还长')
        for k in range(overlap):
            t = (k + 1) / (overlap + 1)
            out[-overlap + k] = (out[-overlap + k][0], p[k], round(t * t * (3 - 2 * t), 4))
        out += [(i,) for i in p[overlap:]]
    return out


def make(job):
    if len(job) == 1:
        return G['done'][job[0]]
    return blend(G['done'][job[0]], G['done'][job[1]], job[2])


def convert(cfg, out):
    """cfg['look'] 里写画布：crop [x, y, 宽, 高]、anchor、bodyHeight、name。返回报告。"""
    out = Path(out).resolve()
    if out.exists():
        raise SystemExit(f'{out} 已存在，换一个新目录')
    look, video = cfg['look'], Path(cfg['video'])
    info = media.probe(video)
    G.clear()
    G['frames'] = [np.round(f * 255).astype(np.uint8) for _, f in media.decode(video, info)]
    h, w = G['frames'][0].shape[:2]
    x, y, cw, ch = look['crop']
    if x < 0 or y < 0 or x + cw > w or y + ch > h:
        raise SystemExit('画布超出了视频画面')
    st = replace(matte.scaled(matte.Settings(), h / 1080), **cfg['settings'])
    m = max(4, int(min(h, w) * st.margin))
    ring = np.ones((h, w), bool)
    ring[m:-m, m:-m] = False
    along = screen.hue(frame(0), ring)
    if along is None:
        raise SystemExit('背景没有明显的色相，用 background: plain')
    G.update(st=st, ring=ring, along=along, crop=(x, y, cw, ch), temporal=cfg['temporal'])
    G['scene'] = one(0)
    mask = screen.by_hue(frame(0), ring, along, st)[0]
    # 机位应当是锁死的，用贴地的一条核对
    G['ref'], G['still'] = gray(frame(0)), align.still_part(mask).astype(F)
    drift = spread_over(camera, list(range(0, len(G['frames']), 4)))
    far = max(float(np.hypot(c.left + (c.scale - 1) * w / 2, c.top + (c.scale - 1) * h * .9)) for c, _ in drift)
    if far > 1:
        raise SystemExit(f'镜头动了 {far:.1f} 像素，这里只接受锁定机位')
    jobs = timeline(np.array(info['pts_ms']), cfg['parts'], cfg['fps'], cfg['overlap'])
    used = sorted({0} | {i for j in jobs for i in j[:2]})
    need = sorted({k for i in used for k in ((i - 1, i, i + 1) if cfg['temporal'] else (i,)) if 0 <= k < len(G['frames'])})
    G['mattes'] = dict(zip(need, spread_over(one, need)))
    done = spread_over(finish, used)
    G['done'] = {i: d for i, (d, _) in zip(used, done)}
    final = spread_over(make, jobs)
    (out / 'aligned').mkdir(parents=True)
    for n, p in enumerate(final):
        png(out / 'aligned' / f'{n:04}.png', canvas.pack(p))
    png(out / 'rest.png', canvas.pack(G['done'][0]))
    report = dict(id=cfg.get('id'), view=cfg['view'], action=cfg['action'], look=look, video=dict(info, sha256=sha(video)), canvas=[cw, ch], crop=[x, y, cw, ch], anchor=look['anchor'],
                  body_height=look['bodyHeight'], camera=dict(mode='locked', checked_px=round(far, 3)), fps=cfg['fps'], parts=cfg['parts'], overlap=cfg['overlap'], jobs=jobs,
                  durations=canvas.fps_durations(len(jobs), cfg['fps']), backdrop=[round(float(v), 4) for v in frame(0)[ring].mean(0)], hue_limit=round(G['scene'].high, 4), settings=asdict(st),
                  noise=[round(G['mattes'][i][4] * 255, 3) for i in used], temporal_mix=[round(k, 4) for _, k in done])
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    return report


def camera(i):
    return (STILL, 1.0) if i == 0 else align.camera(G['ref'], gray(frame(i)), G['still'])


def pack(result, dest):
    """新形象的第一份素材包：待机是第一帧，动作是转换结果。独立的一份，不碰任何旧包。"""
    import shutil
    from . import qa
    result, dest = Path(result), Path(dest).resolve()
    if dest.exists():
        raise SystemExit(f'{dest} 已存在，换一个新目录')
    r = json.loads((result / 'report.json').read_text(encoding='utf-8'))
    look = r['look']
    zones = look.get('zones')
    files = sorted((result / 'aligned').glob('*.png'))
    if len(files) != len(r['durations']):
        raise SystemExit('透明帧与时长对不上')
    for f in files:
        if qa.read(f).shape[:2] != (r['canvas'][1], r['canvas'][0]):
            raise SystemExit(f'{f.name} 画布不对')
    (dest / 'idle').mkdir(parents=True)
    (dest / r['action']).mkdir()
    shutil.copyfile(result / 'rest.png', dest / 'idle' / '000.png')
    idle = dict(frames=[dict(file='idle/000.png', ms=1000)], loop=True, restMs=look.get('restMs', [2500, 6000]))
    if zones:
        idle['zones'] = zones
    act = dict(loop=False, next='idle', frames=[])
    for f, ms in zip(files, r['durations']):
        name = f'{r["action"]}/{f.stem[-3:]}.png'
        shutil.copyfile(f, dest / name)
        act['frames'].append(dict(file=name, ms=ms))
    m = dict(name=look['name'], prototype=True, canvasWidth=r['canvas'][0], canvasHeight=r['canvas'][1], bodyHeight=look['bodyHeight'], facing=look.get('facing', 'right'), anchor=look['anchor'],
             actions={'idle': idle, r['action']: act})
    (dest / 'pet.json').write_text(json.dumps(m, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return dict(frames=len(files) + 1, ms=sum(r['durations']), bytes=sum(p.stat().st_size for p in dest.rglob('*') if p.is_file()))
