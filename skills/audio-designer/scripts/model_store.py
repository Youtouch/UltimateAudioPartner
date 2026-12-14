"""Where the sound models live: a folder inside the tool, never a website.

    python model_store.py status        # which models are installed, and where
    python model_store.py check

The tool loads its models only from disk, with every download switched off. It looks in the
models folder (UAP_MODELS, or models/ at the top of the tool) and then in an existing Hugging Face
cache on this machine, which older installs filled. When a model is in neither, it stops with
ModelsMissing and says how to install it: nothing is marked unreadable and nothing falls back to
file names silently.

Installing (once, by whoever packages the tool): tools/fetch_models.py copies the models from an
existing cache, or downloads them, into the models folder. A tool folder that carries models/ then
runs on a machine with no network at all.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Nothing below may reach the network: transformers and huggingface_hub read these at import.
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')

TOOL = Path(__file__).resolve().parents[3]
# (Hugging Face name, pinned revision or None, folder name, what it does)
MODELS = {
    'mispeech/ced-base': ('db3e14a8db4c21b56b165261c39649741a900e7f', 'ced-base', 'sound labels (default tagger)'),
    'laion/clap-htsat-unfused': (None, 'clap-htsat-unfused', 'audio and text fingerprints for search'),
    'MIT/ast-finetuned-audioset-10-10-0.4593': (None, 'ast-audioset', 'optional tagger (AUDIO_TAGGER=ast)'),
}
TAGGER = 'MIT/ast-finetuned-audioset-10-10-0.4593' if os.environ.get('AUDIO_TAGGER') == 'ast' else 'mispeech/ced-base'
REQUIRED = (TAGGER, 'laion/clap-htsat-unfused')


class ModelsMissing(RuntimeError):
    """A model the tool needs is not on this machine. The message says how to install it."""


def models_dir():
    return Path(os.environ.get('UAP_MODELS') or TOOL / 'models')


def _cache():
    return Path(os.environ.get('HF_HUB_CACHE') or
                Path(os.environ.get('HF_HOME', Path.home() / '.cache' / 'huggingface')) / 'hub')


def _complete(folder):
    return (folder / 'config.json').is_file() and any(
        (folder / w).is_file() for w in ('model.safetensors', 'pytorch_model.bin'))


def find(name):
    """The local folder holding `name`, or None. The tool's models folder first, then a local cache."""
    revision, short, _ = MODELS.get(name, (None, name.split('/')[-1], ''))
    own = models_dir() / short
    if _complete(own):
        return own
    snapshots = _cache() / ('models--' + name.replace('/', '--')) / 'snapshots'
    pinned = [snapshots / revision] if revision else []
    others = sorted(snapshots.glob('*'), key=lambda p: p.stat().st_mtime_ns, reverse=True) if snapshots.is_dir() else []
    for folder in pinned + [p for p in others if p not in pinned]:
        if _complete(folder):
            return folder
    return None


def path(name):
    """str folder for from_pretrained(..., local_files_only=True); raises ModelsMissing."""
    folder = find(name)
    if folder is None:
        raise ModelsMissing(missing_message([name]))
    return str(folder)


def config(name):
    """The model's config.json as a dict, read from disk only; {} when not installed."""
    folder = find(name)
    try:
        return json.loads((folder / 'config.json').read_text(encoding='utf-8')) if folder else {}
    except (OSError, ValueError):
        return {}


def missing_message(names):
    listed = ', '.join(f'{n} ({MODELS.get(n, (None, None, "model"))[2]})' for n in names)
    return (f'The sound models are not installed: {listed}. Nothing was analysed and no file was marked. '
            f'Put the models folder that comes with the tool at {models_dir()} (or point UAP_MODELS at it). '
            f'To build that folder once, run: python tools/fetch_models.py')


def require(names=REQUIRED):
    """Raise ModelsMissing naming every required model that is not installed."""
    missing = [n for n in names if find(n) is None]
    if missing:
        raise ModelsMissing(missing_message(missing))


def status():
    return {name: {'installed': str(find(name)) if find(name) else None, 'for': MODELS[name][2],
                   'required': name in REQUIRED} for name in MODELS}


def check():
    import tempfile
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with patch.dict(os.environ, {'UAP_MODELS': str(tmp / 'models'), 'HF_HUB_CACHE': str(tmp / 'cache')}):
            assert find('laion/clap-htsat-unfused') is None
            try:
                require()
            except ModelsMissing as exc:
                assert TAGGER in str(exc) and 'fetch_models.py' in str(exc), exc
            else:
                raise AssertionError('missing models must raise')
            # A folder in the tool's models directory wins, with no network and no cache.
            own = tmp / 'models' / 'clap-htsat-unfused'
            own.mkdir(parents=True)
            (own / 'config.json').write_text('{"id2label": {"0": "Speech"}}')
            assert find('laion/clap-htsat-unfused') is None, 'config without weights is not installed'
            (own / 'model.safetensors').write_bytes(b'x')
            assert find('laion/clap-htsat-unfused') == own
            assert config('laion/clap-htsat-unfused')['id2label'] == {'0': 'Speech'}
            # An older install's cache still works, offline, at the pinned revision.
            snap = tmp / 'cache' / 'models--mispeech--ced-base' / 'snapshots' / MODELS['mispeech/ced-base'][0]
            snap.mkdir(parents=True)
            (snap / 'config.json').write_text('{}')
            (snap / 'model.safetensors').write_bytes(b'x')
            assert find('mispeech/ced-base') == snap
            require(('mispeech/ced-base', 'laion/clap-htsat-unfused'))
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    print('model_store check: PASS (tool folder, offline cache, loud missing-model error)')


def main():
    parser = argparse.ArgumentParser(
        description='Show where the sound models are installed; they load from disk only, never from a website.',
        epilog='Example: python scripts/model_store.py status',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('cmd', choices=['status', 'check'],
                        help='status lists the models and where each is installed; check runs offline self-checks')
    a = parser.parse_args()
    if a.cmd == 'check':
        return check()
    report = status()
    print(json.dumps({'models_folder': str(models_dir()), 'models': report}, indent=2))
    if any(v['required'] and not v['installed'] for v in report.values()):
        print(missing_message([n for n, v in report.items() if v['required'] and not v['installed']]), file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
