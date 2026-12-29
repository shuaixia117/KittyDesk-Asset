"""视频 → 画布大小的透明帧。全程离线，不改源文件，输出写进新目录。"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from multiprocessing import get_context
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
from PIL import Image

from . import align, canvas, clip, matte, media, temporal
from .canvas import STILL, Place
from .imgops import F, gray, grow, shrink

DEFAULTS = dict(background='plain', rough='auto', matte='fur', fps=16, segment=None, place=None, camera='auto', temporal=True, kernel='area', settings={})
G = {}      # 子进程从父进程继承，不用来回传整段视频


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path):
    """路径都相对配置文件所在的仓库根目录写，也可以写绝对路径。"""
    path = Path(path).resolve()
    c = {**DEFAULTS, **json.loads(path.read_text(encoding='utf-8-sig'))}
    lost = [k for k in ('video', 'pack', 'view', 'action') if not c.get(k)]
    if lost:
        raise SystemExit('配置里还缺：' + '、'.join(lost))
    return c


def png(path, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, optimize=True)


def image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGBA'))


def spread_over(fn, items):
    n = max(1, min(len(items), (os.cpu_count() or 2)))
    if n == 1:
        return [fn(i) for i in items]
    # Linux 上用子进程，直接继承已经解好的视频。Windows 和 macOS 没有可靠的 fork，用线程，慢一些，结果一样
    with (get_context('fork').Pool(n) if sys.platform == 'linux' else ThreadPool(n)) as pool:
        return pool.map(fn, items, 1)


def _frame(i):
    return G['frames'][i].astype(F) / 255


def _camera(i):
    if i == 0:
        return STILL, 1.0
    return align.camera(G['ref'], gray(_frame(i)), G['still'])


def _thumb(i):
    q = G['place'].then(G['cams'][i])
    w, h = G['size']
    return canvas.resample(gray(_frame(i)), (h, w), q.scale, q.left, q.top)


def _onto(a, q, shape):
    """画布上的图放回视频坐标。"""
    return canvas.resample(a.astype(F), shape, 1 / q.scale, -q.left / q.scale, -q.top / q.scale, 'linear')


def _keep(i, shape):
    """第 i 帧里眼睛和鼻子的大概位置。"""
    return _onto(G['keep'], G['place'].then(G['cams'][i]), shape) > .5


def _matte(i):
    """一帧的 alpha、不确定程度、底图和噪声，只存外框里的部分。"""
    rgb, st = _frame(i), G['st']
    shape = rgb.shape[:2]
    inner = outer = None
    if G['rough'] == 'auto':
        mask, plate, _, shadow = matte.rough(rgb, st)
        noise = matte.noise_level(rgb, ~grow(mask, 60))
        plate = matte.shaded(rgb, plate, ~grow(mask, st.reach), shadow)
    else:
        q = G['place'].then(G['cams'][i])
        if G['rough'] == 'pose':
            a = G['pose'][..., 3] / 255
            inner = _onto(shrink(a > .99, G['tight']), q, shape) > .5
            outer = _onto(grow(a > .01, G['loose']), q, shape) > .5
        else:
            m = image(G['rough'] / f'{i:04}.png')[..., 0] > 127
            inner, outer = shrink(m, st.core), grow(m, st.reach)
        mask, noise = inner, matte.noise_level(rgb, ~outer)
        plate = None
        if G['plate'] is not None:
            c = G['cams'][i]
            plate = canvas.resample(np.pad(G['plate'], ((32, 32), (32, 32), (0, 0)), mode='edge'), shape, 1 / c.scale, -c.left / c.scale + 32, -c.top / c.scale + 32, 'cubic')
        elif G['background'] == 'plain':
            plate, _ = matte.surface(rgb, ~outer)
            plate = matte.shaded(rgb, plate, ~outer)
    if G['alpha']:
        alpha = image(G['alpha'] / f'{i:04}.png')[..., 0].astype(F) / 255
        plate = plate if plate is not None else matte.patch(rgb, ~grow(alpha > .01, 4), noise, st)[0]
        box_ = align.around(alpha > .004, 12)
        return box_, alpha[box_], np.zeros_like(alpha[box_]), plate[box_], noise
    box_ = align.around(outer if outer is not None else mask, st.reach + 14)
    cut = lambda a: None if a is None else a[box_]
    if G['matte'] == 'key':
        if plate is None:
            raise SystemExit('纯色基线需要纯色背景')
        alpha, spread, plate = matte.key(cut(rgb), cut(plate), noise, cut(mask), st)
    else:
        alpha, spread, plate = matte.fur(cut(rgb), cut(plate), noise, cut(mask), st, cut(inner), cut(outer))
        if G['cast']:
            alpha = matte.bound(alpha, cut(rgb), plate, G['cast'], _keep(i, shape)[box_])
    return box_, alpha, spread, plate, noise


def _finish(n):
    """第 n 张成品：跨帧稳定、去溢色、缩到画布。"""
    i = G['picks'][n]
    rgb = _frame(i)
    box_, alpha, spread, plate, noise = G['mattes'][i]
    mixed = 0.0
    if G['temporal']:
        others = []
        for j in (i - 1, i + 1):
            if j not in G['mattes']:
                continue
            full = np.zeros(rgb.shape[:2], F)
            full[G['mattes'][j][0]] = G['mattes'][j][1]
            others.append((np.clip(temporal.shift(full, G['cams'][i], G['cams'][j])[box_], 0, 1), temporal.shift(_frame(j), G['cams'][i], G['cams'][j])[box_]))
        alpha, k = temporal.steady(alpha, spread, rgb[box_], max(noise, G['st'].quiet), others)
        mixed = float(k[(alpha > .02) & (alpha < .98)].mean()) if ((alpha > .02) & (alpha < .98)).any() else 0.0
    color = matte.foreground(rgb[box_], plate, alpha, max(noise, G['st'].quiet))
    if G['cast'] and G['matte'] != 'key':
        color = matte.neutral(color, alpha, G['cast'], _keep(i, rgb.shape[:2])[box_])
    a = np.zeros(rgb.shape[:2], F)
    c = np.zeros(rgb.shape, F)
    a[box_], c[box_] = alpha, color
    out = canvas.to_canvas(a, c, G['place'].then(G['cams'][i]), G['size'], G['kernel'])
    png(G['out'] / 'aligned' / f'{n:04}.png', out)
    png(G['out'] / 'alpha' / f'{n:04}.png', np.round(a * 255).astype(np.uint8))
    return round(mixed, 4)


def convert(cfg, out):
    """按配置转换一段视频。返回报告，也写进 out/report.json。"""
    out = Path(out).resolve()
    if out.exists():
        raise SystemExit(f'{out} 已存在，换一个新目录')
    video, pack = Path(cfg['video']), Path(cfg['pack'])
    manifest = json.loads((pack / cfg['view'] / 'pet.json').read_text(encoding='utf-8-sig'))
    size = (manifest['canvasWidth'], manifest['canvasHeight'])
    pose = image(pack / cfg['view'] / manifest['actions']['idle']['frames'][0]['file'])
    info = media.probe(video)
    G.clear()
    G['frames'] = [np.round(f * 255).astype(np.uint8) for _, f in media.decode(video, info)]
    if len(G['frames']) != info['frames']:
        raise SystemExit('解出的帧数与时间戳对不上')
    out.mkdir(parents=True)
    st = matte.scaled(matte.Settings(), G['frames'][0].shape[0] / 1080)
    st = replace(st, **cfg['settings'])
    first = _frame(0)
    guess = Place(**cfg['place']) if cfg['place'] else None
    given = cfg['rough'] not in ('auto', 'pose')
    G.update(st=st, size=size, pose=pose, out=out, kernel=cfg['kernel'], matte=cfg['matte'], temporal=cfg['temporal'], background=cfg['background'],
             rough=Path(cfg['rough']) if given else cfg['rough'], plate=None, alpha=None, cast=None, tight=round(size[1] / 48), loose=round(size[1] / 29))
    # 落位：参考帧只算一次
    mask = matte.rough(first, st)[0] if cfg['rough'] == 'auto' else image(G['rough'] / '0000.png')[..., 0] > 127 if given else None
    if mask is None and guess is None:
        raise SystemExit('背景有花纹时要在 place 里给一个大概的位置')
    place, match = align.landing(pose, first, mask, guess)
    if match < .8:
        if mask is None:
            raise SystemExit(f'参考姿势对不上（相关 {match:.2f}），检查 place 和 view')
        a = manifest['anchor']
        place = align.by_anchor(mask, (a['x'], a['y']), manifest['bodyHeight'])
    G['place'] = place
    if mask is None:
        mask = _onto(pose[..., 3] / 255, place, first.shape[:2]) > .5
    if cfg['background'] not in ('plain', 'patterned'):
        G['plate'] = image(cfg['background'])[..., :3].astype(F) / 255
        G['background'] = 'plate'
    tone = None
    if G['background'] == 'plain':
        flat = matte.surface(first, align.outside(mask, 40))[0]
        tone = [round(float(v), 4) for v in flat.mean((0, 1))]
        if match >= .8:                         # 姿势对不上就不知道眼睛在哪，宁可不约束，让检查报出来
            G['cast'] = matte.cast(first, flat, shrink(mask, round(40 * first.shape[0] / 1080)))      # 整段共用，毛色范围不逐帧变
        if G['cast']:
            G['keep'] = matte.features(pose[..., :3].astype(F) / 255, pose[..., 3] > 127, G['cast'])
    # 镜头：有花纹的背景看背景，纯色背景看贴地的一条
    G['ref'] = gray(first)
    G['still'] = (align.outside(mask, 40) if cfg['background'] != 'plain' else align.still_part(mask)).astype(F)
    every = list(range(len(G['frames'])))
    if cfg['camera'] == 'locked':
        found = [(STILL, 1.0)] * len(every)
    else:
        found = spread_over(_camera, every)
    G['cams'] = [c for c, _ in found]
    # 选段
    thumbs = spread_over(_thumb, every)
    region = shrink(pose[..., 3] > 252, 2)
    rest = gray(pose[..., :3].astype(F) / 255)
    if cfg['segment']:
        a, b = (int(np.searchsorted(info['pts_ms'], t + .5, 'right') - 1) for t in cfg['segment'])
        why = dict(manual=True)
    else:
        a, b, why = clip.choose(thumbs, region, info['pts_ms'], rest)
    picks = clip.pick(info['pts_ms'], a, b, cfg['fps'])
    need = sorted({j for i in picks for j in ((i - 1, i, i + 1) if cfg['temporal'] else (i,)) if 0 <= j < len(every)})
    if isinstance(cfg['matte'], dict):
        G['alpha'] = external(cfg['matte'], out, need)
    G['picks'] = picks
    G['mattes'] = dict(zip(need, spread_over(_matte, need)))
    mixed = spread_over(_finish, list(range(len(picks))))
    drift = [float(np.hypot(c.scale * first.shape[1] / 2 + c.left - first.shape[1] / 2, c.scale * first.shape[0] / 2 + c.top - first.shape[0] / 2)) for c in G['cams']]
    report = dict(id=cfg.get('id'), view=cfg['view'], action=cfg['action'], video=dict(info, sha256=sha(video)), canvas=size, anchor=manifest['anchor'], body_height=manifest['bodyHeight'],
                  place=dict(asdict(place), match=round(match, 4)), camera=dict(mode=cfg['camera'], max_drift_px=round(max(drift), 3), lowest_match=round(min(m for _, m in found), 4),
                  frames=[{k: round(v, 5) for k, v in asdict(c).items()} for c in G['cams']]),
                  segment=dict(first=a, last=b, start_ms=info['pts_ms'][a], end_ms=info['pts_ms'][b], **why), fps=cfg['fps'], picks=picks, picks_ms=[info['pts_ms'][i] for i in picks],
                  durations=canvas.fps_durations(len(picks), cfg['fps']), method=cfg['matte'] if isinstance(cfg['matte'], str) else dict(external=cfg['matte'].get('name', 'command')),
                  background=G['background'], backdrop=tone, hue_guard=bool(G['cast']), spots=cfg.get('spots'), rough='given' if given else cfg['rough'], kernel=cfg['kernel'], settings=asdict(st), noise=[round(G['mattes'][i][4] * 255, 3) for i in picks], temporal_mix=mixed)
    (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    return report


def external(spec, out, need):
    """换用别的抠像程序：把要用的帧存成 PNG，跑一条命令，再读回同名的灰度 alpha。"""
    frames, alpha = out / 'external' / 'frames', out / 'external' / 'alpha'
    alpha.mkdir(parents=True)
    for i in need:
        png(frames / f'{i:04}.png', G['frames'][i])
    cmd = [str(a).format(frames=frames, alpha=alpha) for a in spec['command']]
    if not shutil.which(cmd[0]):
        raise SystemExit(f'找不到 {cmd[0]}')
    subprocess.run(cmd, check=True)
    lost = [i for i in need if not (alpha / f'{i:04}.png').is_file()]
    if lost:
        raise SystemExit(f'外部抠像少了 {len(lost)} 帧，第一张是 {lost[0]:04}.png')
    return alpha
