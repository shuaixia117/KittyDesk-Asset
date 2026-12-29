"""读写视频：ffprobe 取时间和颜色信息，ffmpeg 按原始分辨率解码。只处理本地文件。"""
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from .imgops import F


def run(cmd, **kw):
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, **kw)
    except FileNotFoundError:
        raise SystemExit(f'找不到 {cmd[0]}，先安装 FFmpeg 并加入 PATH') from None
    if r.returncode:
        raise SystemExit(f"{cmd[0]} 失败：{r.stderr.decode('utf-8', 'replace')[-600:]}")
    return r.stdout


def probe(path):
    """时间基准、每帧时间戳、分辨率、方向、像素长宽比、颜色和时长。"""
    path = Path(path)
    info = json.loads(run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-show_format', '-of', 'json', path]))
    if not info['streams']:
        raise SystemExit(f'{path.name} 里没有视频')
    s = info['streams'][0]
    frames = json.loads(run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames', '-show_entries',
                             'frame=pts,best_effort_timestamp,duration,pkt_duration', '-of', 'json', path]))['frames']
    base = Fraction(s['time_base'])
    pts = [int(f.get('pts', f.get('best_effort_timestamp'))) for f in frames]
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise SystemExit('时间戳不是递增的，先重新封装')
    last = frames[-1].get('duration') or frames[-1].get('pkt_duration') or (pts[-1] - pts[-2] if len(pts) > 1 else 0)
    ms = [float(p * base * 1000) for p in pts]
    gaps = [b - a for a, b in zip(ms, ms[1:])]
    turn = 0
    for d in s.get('side_data_list', []):
        turn = int(d.get('rotation', turn))
    turn = int(s.get('tags', {}).get('rotate', turn)) % 360
    sar = s.get('sample_aspect_ratio', '1:1').replace(':', '/')
    sar = Fraction(sar) if not sar.startswith('0') else Fraction(1)
    return dict(file=path.name, codec=s['codec_name'], pix_fmt=s['pix_fmt'], width=s['width'], height=s['height'], rotation=turn,
                sample_aspect=str(sar), time_base=s['time_base'], average_rate=s.get('avg_frame_rate'), nominal_rate=s.get('r_frame_rate'),
                variable_rate=bool(gaps) and max(gaps) - min(gaps) > 1.5, frames=len(pts), pts_ms=[round(m, 3) for m in ms],
                end_ms=round(ms[-1] + float(int(last) * base * 1000), 3), color_range=s.get('color_range', 'unknown'),
                color_space=s.get('color_space', 'unknown'), color_primaries=s.get('color_primaries', 'unknown'),
                color_transfer=s.get('color_transfer', 'unknown'))


def shape(info):
    """转正、方像素之后的 (高, 宽)。"""
    w, h = info['width'], info['height']
    w = round(w * Fraction(info['sample_aspect']))
    return (w, h) if info['rotation'] in (90, 270) else (h, w)


def decode(path, info=None, indexes=None):
    """逐帧产出 (序号, float32 RGB 0..1)。不改变帧率，不缩小，色度用双三次放大。"""
    info = info or probe(path)
    h, w = shape(info)
    space = info['color_space']
    if space in ('unknown', 'unspecified'):   # 没写时按惯例：高清用 709，标清用 601
        space = 'bt709' if info['height'] >= 720 else 'smpte170m'
    scale = (f"scale={w if info['rotation'] not in (90, 270) else h}:{h if info['rotation'] not in (90, 270) else w}:in_color_matrix={_matrix(space)}"
             ':flags=bicubic+accurate_rnd+full_chroma_int+full_chroma_inp')
    if info['pix_fmt'].startswith(('gbr', 'rgb', 'bgr')):
        scale = 'null'
    turn = {90: 'transpose=2,', 270: 'transpose=1,', 180: 'hflip,vflip,'}.get(info['rotation'], '')
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-noautorotate', '-i', str(path), '-map', '0:v:0', '-fps_mode', 'passthrough', '-vf',
                          scale + ',' + turn + 'format=rgb24,settb=1/1000,setpts=N', '-enc_time_base', '1/1000', '-f', 'rawvideo', '-'], stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)   # 时间戳另由 probe 读，这里只管一帧不多一帧不少
    want = None if indexes is None else set(indexes)
    size = w * h * 3
    i = 0
    try:
        while True:
            b = p.stdout.read(size)
            if len(b) < size:
                break
            if want is None or i in want:
                yield i, np.frombuffer(b, np.uint8).reshape(h, w, 3).astype(F) / 255
            i += 1
            if want is not None and i > max(want):
                break
    finally:
        p.stdout.close()
        p.kill()
        p.wait()


def _matrix(space):
    return {'bt709': 'bt709', 'smpte170m': 'smpte170m', 'bt470bg': 'bt470bg', 'bt2020nc': 'bt2020', 'gbr': 'bt709'}.get(space, 'bt709')


def encode(path, frames, durations_ms, crf=16, lossless=False):
    """把 uint8 RGB 帧写成 MP4，按给定时长逐帧排时间，可以是变帧率。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    first = next(it := iter(frames))
    h, w = first.shape[:2]
    d = [float(x) for x in durations_ms]
    at = '+'.join(f'gte(N,{i + 1})*{round(x * 90)}' for i, x in enumerate(d[:-1])) or '0'
    if lossless:
        shape, codec = 'format=rgb24', ['-c:v', 'libx264rgb', '-qp', '0']
    else:
        shape = 'scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p'
        codec = ['-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '1000', '-i', '-', '-vf',
           f"{shape},settb=1/90000,setpts='{at}'", '-fps_mode', 'passthrough', '-enc_time_base', '1/90000', *codec, '-preset', 'medium',
           '-video_track_timescale', '90000', '-map_metadata', '-1', '-fflags', '+bitexact', '-flags:v', '+bitexact', '-movflags', '+faststart', str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    p.stdin.write(first.tobytes())
    for a in it:
        p.stdin.write(a.tobytes())
    err = p.communicate()[1]
    if p.returncode:
        raise SystemExit('ffmpeg 失败：' + err.decode('utf-8', 'replace')[-600:])
    return path
