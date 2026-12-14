"""Fill the tool's models/ folder once, so the tool runs with no network afterwards.

    python tools/fetch_models.py --from-cache     # copy from this machine's Hugging Face cache (offline)
    python tools/fetch_models.py                  # download (packaging or CI only; needs network once)
    python tools/fetch_models.py --ast            # also the optional AST tagger

The tool itself never downloads: it loads only from models/ (or UAP_MODELS), then a local cache.
Ship the filled models/ folder with the tool and the user needs no website, account or sign-in.
CED-base and LAION CLAP are Apache-2.0 and AST is BSD-3-Clause, so the weights may be redistributed
with their licence notices (see NOTICE).
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'skills' / 'audio-designer' / 'scripts'))
import model_store  # noqa: E402  (sets the offline switches; downloads below opt back in explicitly)

SKIP = ('*.onnx', '*.msgpack', '*.h5', '*.ot', 'flax_model*', 'tf_model*', 'rust_model*', '.gitattributes')
LICENCE = {'mispeech/ced-base': 'Apache-2.0', 'laion/clap-htsat-unfused': 'Apache-2.0',
           'MIT/ast-finetuned-audioset-10-10-0.4593': 'BSD-3-Clause'}


def copy_from_cache(name, target):
    folder = model_store.find(name)
    if folder is None or folder == target:
        return folder
    shutil.copytree(folder, target, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(*SKIP))  # cache files are symlinks: copytree follows them
    return target


def download(name, revision, target):
    os.environ['HF_HUB_OFFLINE'] = '0'
    from huggingface_hub import snapshot_download
    snapshot_download(name, revision=revision, local_dir=str(target), ignore_patterns=list(SKIP))
    return target


def extras(name, target, offline):
    """Files the model's code would fetch from other pages when it loads, stored beside its weights."""
    for repo, filename in model_store.EXTRAS.get(name, []):
        if (target / filename).is_file():
            continue
        local = model_store.extra(repo, filename)
        if local is not None:
            shutil.copy2(local, target / filename)
        elif not offline:
            os.environ['HF_HUB_OFFLINE'] = '0'
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo, filename, local_dir=str(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog='Example: python tools/fetch_models.py --from-cache')
    parser.add_argument('--from-cache', action='store_true', help='copy from the local cache only; never download')
    parser.add_argument('--ast', action='store_true', help='also install the optional AST tagger')
    a = parser.parse_args()
    out = model_store.models_dir()
    out.mkdir(parents=True, exist_ok=True)
    names = list(model_store.REQUIRED) + (['MIT/ast-finetuned-audioset-10-10-0.4593'] if a.ast else [])
    failed = []
    for name in names:
        revision, short, what = model_store.MODELS[name]
        target = out / short
        if model_store._complete(target, name):
            print(f'{name}: already in {target}')
            continue
        got = copy_from_cache(name, target)
        if (got is None or not (target / 'config.json').is_file()) and not a.from_cache:
            got = download(name, revision, target)
        if got is not None:
            extras(name, target, a.from_cache)
        if got is None or not model_store._complete(target, name):
            failed.append(name)
            print(f'{name}: not found' + (' in the local cache' if a.from_cache else ''), file=sys.stderr)
            continue
        (target / 'SOURCE.txt').write_text(f'{name} revision {revision or "latest"}; licence {LICENCE[name]}; {what}\n',
                                           encoding='utf-8')
        print(f'{name}: installed in {target}')
    if failed:
        sys.exit(1)
    print(f'Models ready in {out}. The tool now runs with no network.')


if __name__ == '__main__':
    main()
