"""把检查过的透明帧放进素材包的副本，只换一个动作，其余文件和字段原样保留。"""
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image

from . import qa

MOVING = ('start', 'walk', 'stop')


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write_json(p, d):
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def clips(manifest):
    for group in ('actions', 'turns'):
        for name, a in manifest.get(group, {}).items():
            yield f'{group}.{name}', a


def digest(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(root).rglob('*')) if p.is_file()}


def build(result, base, dest, label=None, force=False):
    """result 是 convert 的输出，base 是原素材包，dest 要是新目录。返回核对结果。"""
    result, base, dest = Path(result), Path(base), Path(dest).resolve()
    if dest.exists() or base.resolve() in dest.parents:
        raise SystemExit('输出要用素材包以外的新目录')
    report = read_json(result / 'report.json')
    view, action = report['view'], report['action']
    if action in MOVING:
        raise SystemExit(f'{action} 会带着她移动，每帧的 forward 和 stop.enter 都要重新量，不能只换图')
    files = sorted((result / 'aligned').glob('*.png'))
    if [f.name for f in files] != [f'{i:04}.png' for i in range(len(files))] or len(files) != len(report['durations']):
        raise SystemExit('透明帧不连续，或与时长对不上')
    shutil.copytree(base, dest)
    home = dest / view
    m = read_json(home / 'pet.json')
    frames = [qa.read(f) for f in files]
    if any(f.shape[:2] != (m['canvasHeight'], m['canvasWidth']) for f in frames):
        raise SystemExit('画布大小与素材包不一致')
    rest = qa.read(home / m['actions']['idle']['frames'][0]['file'])
    ends = dict(start_rest=qa.mad(frames[0], rest), end_rest=qa.mad(frames[-1], rest), start_end=qa.mad(frames[0], frames[-1]))
    bad = [k for k, v in ends.items() if v > qa.LIMITS[k]]
    if bad and not force:
        shutil.rmtree(dest)
        raise SystemExit(f'首尾与静息姿态差太多：{ {k: round(v, 3) for k, v in ends.items()} }，重选入点和出点，不要硬塞待机图')
    folder = home / 'clips' / action
    folder.mkdir(parents=True)
    old = m['actions'].get(action, dict(loop=False, next='idle'))
    new = {k: v for k, v in old.items() if k not in ('frames', 'pattern', 'count', 'frameMs')}
    new['frames'] = []
    for f, ms in zip(files, report['durations']):
        shutil.copyfile(f, folder / f.name)
        new['frames'].append(dict(file=f'clips/{action}/{f.name}', ms=ms))
    m['actions'][action] = new
    label = label or f'{view}/{action} 试验'
    m['name'] = f"{m['name']} + {label}"
    write_json(home / 'pet.json', m)
    root = read_json(dest / 'pet.json')
    root['name'] = f"{root['name']} + {label}"
    write_json(dest / 'pet.json', root)
    return verify(base, dest, view, action) | dict(ends={k: round(v, 3) for k, v in ends.items()})


def verify(base, dest, view, action):
    """与原包比：除了换掉的动作和名字，其余都不能变；清单里写的图都要在，四个方向和八段转身都还在。"""
    a, b = digest(base), digest(dest)
    allowed = {'pet.json', f'{view}/pet.json'}
    changed = [k for k in a if b.get(k) != a[k] and k not in allowed]
    added = [k for k in b if k not in a]
    if changed or any(not k.startswith(f'{view}/clips/{action}/') for k in added):
        raise SystemExit(f'改到了不该改的文件：{(changed + added)[:5]}')
    old, new = read_json(Path(base) / view / 'pet.json'), read_json(Path(dest) / view / 'pet.json')
    for d in (old, new):
        d.pop('name')
        d['actions'].pop(action, None)
    if old != new:
        raise SystemExit('清单里别的字段变了')
    views = read_json(Path(dest) / 'pet.json')['views']
    turns = frames = 0
    for v, folder in views.items():
        m = read_json(Path(dest) / folder / 'pet.json')
        turns += len(m.get('turns', {}))
        for name, c in clips(m):
            for f in c['frames']:
                frames += 1
                p = Path(dest) / folder / f['file']
                if not p.is_file():
                    raise SystemExit(f'{v} {name} 缺图 {f["file"]}')
                with Image.open(p) as im:
                    if im.size != (m['canvasWidth'], m['canvasHeight']) or im.mode != 'RGBA':
                        raise SystemExit(f'{v} {name} 画布或格式不对 {f["file"]}')
    return dict(views=sorted(views), turns=turns, png=sum(k.endswith('.png') for k in b), added=len(added), frames_checked=frames, unchanged=len(a) - len(allowed))


def solo(pack, view, dest):
    """单独一个方向的小包，只带待机和能独立播放的动作，方便先看一眼。不能代替四向包的验收。"""
    pack, dest = Path(pack), Path(dest)
    m = read_json(pack / view / 'pet.json')
    m.pop('turns', None)
    m['actions'] = {k: v for k, v in m['actions'].items() if k in ('idle', 'blink', 'ear', 'tail', 'petHead', 'sleep')}
    for a in m['actions'].values():
        for f in a['frames']:
            (dest / f['file']).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(pack / view / f['file'], dest / f['file'])
    write_json(dest / 'pet.json', m)
