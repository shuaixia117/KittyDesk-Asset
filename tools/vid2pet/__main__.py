"""视频转桌宠动画。全程离线。用法：python tools/vid2pet 命令 …

  probe   视频                         看时间戳、分辨率、方向和颜色
  synth   新目录 [--background gray]   用已有透明帧合成带背景的测试视频，附真值
  convert 配置.json 新目录             抽帧、扣镜头漂移、抠像、稳定、缩到画布
  check   转换结果 [--truth 目录]      自动检查，出对照图和对照视频
  pack    转换结果 新目录              放进四向包的副本，另出一个单方向小包
  demo    新目录 [--background gray]   从合成到打包整条跑一遍
"""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vid2pet import look, media, pack, pipeline, qa, synth   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def new(path):
    p = Path(path).resolve()
    if p.exists():
        raise SystemExit(f'{p.name} 已存在，换一个新目录')
    return p


def baseline(args):
    p = Path(args.pack or ROOT / 'baseline')
    if not (p / 'pet.json').is_file():
        raise SystemExit('先运行 python tools/restore.py 还原 baseline，或用 --pack 指定四向包')
    return p


def settle(cfg):
    """配置里的相对路径从仓库根目录算起。"""
    for k in ('video', 'pack'):
        cfg[k] = str((ROOT / cfg[k]).resolve())
    for k, plain in (('background', ('plain', 'patterned')), ('rough', ('auto', 'pose'))):
        if cfg[k] not in plain:
            cfg[k] = str((ROOT / cfg[k]).resolve())
    return cfg


def check(result, base, truth=None, other=None):
    """other 是同一段视频的另一份转换结果，只加进对照图和对照视频。"""
    result = Path(result)
    r = pack.read_json(result / 'report.json')
    m = pack.read_json(Path(base) / r['view'] / 'pet.json')
    home = Path(base) / r['view']
    frames = [qa.read(f) for f in sorted((result / 'aligned').glob('*.png'))]
    rest = qa.read(home / m['actions']['idle']['frames'][0]['file'])
    art = [qa.read(home / f['file']) for f in m['actions'][r['action']]['frames']] if r['action'] in m['actions'] else []
    out = dict(checks=qa.blind(frames, rest, m['anchor'], r.get('backdrop')))
    if art:
        out['original'] = {k: v for k, v in qa.blind(art, rest, m['anchor']).items() if k in ('step_max', 'flicker', 'ground_px', 'near_black')}
    # 动作本身幅度大，毛边变化就多，所以闪烁不低于原版同一动作
    out['verdict'] = qa.judge(out['checks'], qa.LIMITS | dict(flicker=max(qa.LIMITS['flicker'], out['original']['flicker'] if art else 0)))
    pair = art
    if truth:
        out['truth'], rows = qa.against_truth(result, truth, base, r)
        out['verdict'] |= qa.judge(out['truth'], qa.TRUTH_LIMITS)
        qa.table(result / 'truth.csv', rows)
        pair = qa.picture(truth, base, r)
    columns = ([('original', pair)] if pair else []) + [('converted', frames)]
    if other:
        columns.insert(-1, ('other', [qa.read(f) for f in sorted((Path(other) / 'aligned').glob('*.png'))]))
    n = min(out['checks']['step_worst'], len(frames) - 1)
    spots = r.get('spots') or default_spots(rest)
    qa.closeups(result / 'closeups.png', [(k, f[min(n, len(f) - 1)]) for k, f in columns], spots)
    qa.compare_video(result / 'compare.mp4', columns, r['durations'])
    out['passed'] = all(v['ok'] for v in out['verdict'].values())
    pack.write_json(result / 'qa.json', out)
    return out


def default_spots(rest, w=44, h=36):
    """耳尖、胸侧、左右两头贴地的毛（侧面时有一头是尾巴）和足底的大概位置，按静息姿态的外框推。配置里写了 spots 时以配置为准。"""
    import numpy as np
    ys, xs = np.nonzero(rest[..., 3] > 25)
    left, right, top, foot = xs.min(), xs.max(), ys.min(), ys.max()
    head = np.nonzero(rest[top:top + 12, :, 3].max(0) > 25)[0]
    fit = lambda x, y: [int(np.clip(x, 0, rest.shape[1] - w)), int(np.clip(y, 0, rest.shape[0] - h)), w, h]
    return dict(ear=fit(head.min() - 12, top - 6), chest=fit(left + (right - left) * .12, top + (foot - top) * .52),
                low_left=fit(left - 4, foot - h + 8), low_right=fit(right - w + 4, foot - h + 8), feet=fit((left + right) / 2 - w / 2, foot - h + 8))


def show(o):
    print(json.dumps(o, ensure_ascii=False, indent=1))


def main():
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding='utf-8')            # Windows 的控制台不一定是 UTF-8
    p = argparse.ArgumentParser(prog='python tools/vid2pet', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    a = s.add_parser('probe')
    a.add_argument('video')
    for name in ('synth', 'demo'):
        a = s.add_parser(name)
        a.add_argument('out')
        a.add_argument('--background', default='gray', choices=[*synth.BACKDROPS, 'texture'])
        a.add_argument('--view', default='front')
        a.add_argument('--action', default='blink')
        a.add_argument('--hairs', type=int, default=0, help='沿轮廓另加多少根细毛')
        a.add_argument('--shadow', action='store_true', help='脚下加一片柔和的影子')
        a.add_argument('--matte', default='fur', choices=['fur', 'key'])
        a.add_argument('--pack')
    a = s.add_parser('convert')
    a.add_argument('config')
    a.add_argument('out')
    a = s.add_parser('check')
    a.add_argument('result')
    a.add_argument('--truth')
    a.add_argument('--other', help='同一段视频的另一份转换结果，放进对照图里一起看')
    a.add_argument('--pack')
    a = s.add_parser('pack')
    a.add_argument('result')
    a.add_argument('out')
    a.add_argument('--pack')
    a.add_argument('--force', action='store_true', help='首尾对不上也打包，只用于排查')
    args = p.parse_args()
    if args.cmd == 'probe':
        show(media.probe(args.video))
    elif args.cmd == 'synth':
        print(synth.make(baseline(args), args.view, args.action, new(args.out), args.background, hairs=args.hairs, shadow=args.shadow))
    elif args.cmd == 'convert':
        cfg = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
        if 'look' in cfg:                            # 新形象：没有旧素材可对位，用绿幕或蓝幕的真实视频起头
            r = look.convert(look.settle(cfg, ROOT), new(args.out))
            show({k: r[k] for k in ('id', 'canvas', 'anchor', 'parts', 'overlap', 'camera')} | dict(frames=len(r['jobs']), ms=sum(r['durations'])))
            return
        r = pipeline.convert(settle(pipeline.load_config(args.config)), new(args.out))
        show({k: r[k] for k in ('id', 'place', 'picks', 'durations', 'method')} | dict(segment={k: v for k, v in r['segment'].items() if k != 'motion'}))
    elif args.cmd == 'check':
        o = check(args.result, baseline(args), args.truth, args.other)
        show(dict(passed=o['passed'], verdict=o['verdict']))
        sys.exit(0 if o['passed'] else 1)
    elif args.cmd == 'pack':
        r = pack.read_json(Path(args.result) / 'report.json')
        show(look.pack(args.result, new(args.out)) if 'look' in r else package(args.result, baseline(args), new(args.out), args.force))
    else:
        demo(args)


def package(result, base, out, force=False):
    r = pack.build(result, base, out / 'pack', force=force)
    pack.solo(out / 'pack', pack.read_json(Path(result) / 'report.json')['view'], out / 'solo')
    return r


def demo(args):
    out, base = new(args.out), baseline(args)
    video = synth.make(base, args.view, args.action, out / 'source', args.background, hairs=args.hairs, shadow=args.shadow)
    print('合成好了', video.name)
    cfg = {**pipeline.DEFAULTS, 'id': 'demo', 'video': str(video), 'pack': str(base), 'view': args.view, 'action': args.action, 'matte': args.matte}
    if args.background == 'texture':
        cfg.update(background='patterned', rough='pose', place=dict(scale=3.5, left=230, top=36))
    pipeline.convert(cfg, out / 'result')
    o = check(out / 'result', base, out / 'source' / 'truth')
    show(dict(passed=o['passed'], verdict=o['verdict']))
    if o['checks']['empty'] or not all(o['verdict'][k]['ok'] for k in ('start_rest', 'end_rest', 'start_end')):
        sys.exit(1)
    show(package(out / 'result', base, out / 'import'))
    sys.exit(0 if o['passed'] else 1)


if __name__ == '__main__':
    main()
