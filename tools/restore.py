"""Restore v1.3.3 from checked archives, without network or credentials."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PACKS = ROOT / 'packs'
TARGET = ROOT / 'baseline'

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def restore(dest):
    shutil.copytree(ROOT / 'manifests', dest)
    seen = set()
    for name, digest in read(PACKS / 'index.json').items():
        require(Path(name).name == name and name.endswith('.zip'), name)
        src = PACKS / name
        require(hashlib.sha256(src.read_bytes()).hexdigest() == digest, name)
        with zipfile.ZipFile(src) as archive:
            for entry in archive.infolist():
                key = entry.filename
                p = PurePosixPath(key)
                require(not p.is_absolute() and '..' not in p.parts and chr(92) not in key and ':' not in key and p.suffix == '.png', key)
                require(p.parts[0] == name.split('-')[0] and key not in seen, key)
                data = archive.read(entry)
                require(data[:8] == bytes.fromhex('89504e470d0a1a0a') and data[16:26] == bytes.fromhex('000001a0000001200806'), key)
                seen.add(key)
                (dest / p).parent.mkdir(exist_ok=True, parents=True)
                (dest / p).write_bytes(data)
    require(len(seen) == 874, 'unexpected PNG count')
    views = read(dest / 'pet.json')['views']
    require(set(views) == {'front', 'back', 'left', 'right'}, 'views')
    for view, folder in views.items():
        require(view == folder, folder)
        manifest = read(dest / view / 'pet.json')
        for group in ['actions', 'turns']:
            for clip in manifest[group].values():
                for frame in clip['frames']:
                    require(view + '/' + frame['file'] in seen, frame['file'])
        if view in ('left','right'):
            actions = manifest['actions']
            for k, expected in [('start',100.575),('walk',107.28),('stop',113.985)]:
                require(abs(sum(f['forward'] for f in actions[k]['frames']) - expected)<1e-5, k)
            for k in ['start','walk']:
                require(len(actions['stop']['enter'][k]) == len(actions[k]['frames']), k)

if __name__ == '__main__':
    if TARGET.exists():
        raise SystemExit('baseline already exists. Move it aside to preserve edits.')
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        output = Path(temp) / 'baseline'
        restore(output)
        output.rename(TARGET)
    print('OK: 874 PNG files, 4 views, frame references and movement metadata')
