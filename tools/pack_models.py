"""Pack the models/ folder into one file, and unpack that file safely: the one-download setup.

    python tools/pack_models.py pack --out dist      # after tools/fetch_models.py; writes the .tar and its hash
    python tools/pack_models.py unpack FILE.tar      # what fetch_models.py does after it downloads the package
    python tools/pack_models.py check

The package is a plain tar (weights do not compress) with sorted names and fixed times and owners, so the
same models always give the same file and the same SHA-256. tools/models_release.json pins that hash: a
download that does not match it is refused before anything is unpacked.
"""

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'skills' / 'audio-designer' / 'scripts'))
import model_store  # noqa: E402

PIN = HERE / 'models_release.json'
NAME = 'uap-models-v1.tar'


def release():
    """{'tag', 'asset', 'url', 'bytes', 'sha256'}; sha256 is empty until a package has been published."""
    return json.loads(PIN.read_text(encoding='utf-8'))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pack(models, out, names):
    """One tar of the required model folders (plus any extra ones present), deterministic."""
    out.mkdir(parents=True, exist_ok=True)
    target = out / NAME
    shorts = [model_store.MODELS[n][1] for n in names]
    missing = [s for s, n in zip(shorts, names) if not model_store._complete(models / s, n)]
    if missing:
        raise SystemExit(f'models missing or incomplete in {models}: {", ".join(missing)}. '
                         'Run python tools/fetch_models.py --from-hf first.')
    files = sorted(p for s in shorts for p in (models / s).rglob('*') if p.is_file())
    with tarfile.open(target, 'w', format=tarfile.PAX_FORMAT) as tar:
        for p in files:
            info = tar.gettarinfo(str(p), arcname=p.relative_to(models).as_posix())
            info.mtime, info.uid, info.gid, info.uname, info.gname, info.mode = 0, 0, 0, '', '', 0o644
            with open(p, 'rb') as f:
                tar.addfile(info, f)
    digest, size = sha256(target), target.stat().st_size
    (out / (NAME + '.sha256')).write_text(f'{digest}  {NAME}\n', encoding='utf-8')
    return target, digest, size


def unpack(package, models, want_sha=None, want_bytes=None):
    """Check the package against the pinned hash, then extract regular files only, inside models/ only."""
    package = Path(package)
    if want_bytes and package.stat().st_size != want_bytes:
        raise ValueError(f'{package.name} is {package.stat().st_size} bytes, expected {want_bytes}: not the published package')
    if want_sha:
        got = sha256(package)
        if got != want_sha:
            raise ValueError(f'{package.name} has SHA-256 {got}, expected {want_sha}: not the published package')
    models.mkdir(parents=True, exist_ok=True)
    root = models.resolve()
    with tarfile.open(package, 'r') as tar:
        members = tar.getmembers()
        for m in members:
            dest = (root / m.name).resolve()
            if not (m.isfile() or m.isdir()) or os.path.isabs(m.name) or root not in dest.parents:
                raise ValueError(f'unsafe entry in {package.name}: {m.name}')
        for m in members:
            if m.isfile():
                dest = root / m.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(m) as src, open(dest, 'wb') as f:
                    while block := src.read(1 << 20):
                        f.write(block)
    return [m.name for m in members if m.isfile()]


def check():
    pin = release()
    assert set(pin) >= {'tag', 'asset', 'url', 'bytes', 'sha256'}, pin
    assert pin['url'].startswith('https://github.com/Youtouch/UltimateAudioPartner/releases/download/'), pin['url']
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        models = tmp / 'models'
        for name in model_store.REQUIRED:
            folder = models / model_store.MODELS[name][1]
            folder.mkdir(parents=True)
            for f in ('config.json', 'model.safetensors'):
                (folder / f).write_text('{}', encoding='utf-8')
            for _, extra in model_store.EXTRAS.get(name, []):
                (folder / extra).write_text('index,mid,display_name\n', encoding='utf-8')
        names = list(model_store.REQUIRED)
        _, a, size = pack(models, tmp / 'one', names)
        _, b, _ = pack(models, tmp / 'two', names)
        assert a == b, 'packing twice must give the same file'
        out = tmp / 'unpacked'
        got = unpack(tmp / 'one' / NAME, out, a, size)
        assert got and all((out / g).is_file() for g in got), got
        try:
            unpack(tmp / 'one' / NAME, out, '0' * 64)
            raise AssertionError('a wrong hash must be refused')
        except ValueError:
            pass
        bad = tmp / 'bad.tar'
        with tarfile.open(bad, 'w') as tar:
            data = b'x'
            info = tarfile.TarInfo('../escape.txt')
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        try:
            unpack(bad, out)
            raise AssertionError('an entry outside models/ must be refused')
        except ValueError:
            pass
        assert not (tmp / 'escape.txt').exists()
    print('pack_models check: PASS (same models give the same file, wrong hash and escaping paths refused)')


def main():
    parser = argparse.ArgumentParser(
        description='Pack the models folder into one hash-checked file, or unpack that file safely.',
        epilog='Example: python tools/pack_models.py pack --out dist')
    parser.add_argument('cmd', choices=['pack', 'unpack', 'check'],
                        help='pack writes the package and its hash; unpack checks and installs one; check self-tests')
    parser.add_argument('package', nargs='?', help='for unpack: the downloaded .tar')
    parser.add_argument('--out', default='dist', help='for pack: folder for the .tar and its .sha256')
    parser.add_argument('--ast', action='store_true', help='for pack: also include the optional AST tagger')
    a = parser.parse_args()
    if a.cmd == 'check':
        return check()
    models = model_store.models_dir()
    if a.cmd == 'pack':
        names = list(model_store.REQUIRED) + (['MIT/ast-finetuned-audioset-10-10-0.4593'] if a.ast else [])
        target, digest, size = pack(models, Path(a.out), names)
        print(json.dumps({'asset': target.name, 'bytes': size, 'sha256': digest}))
    else:
        if not a.package:
            parser.error('unpack needs the downloaded package file')
        pin = release()
        got = unpack(a.package, models, pin['sha256'] or None, pin['bytes'] or None)
        print(f'{len(got)} files unpacked into {models}')


if __name__ == '__main__':
    main()
