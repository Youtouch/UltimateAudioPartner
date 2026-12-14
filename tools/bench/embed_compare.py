"""Compare audio-text embedding models for search on ESC-50: today's LAION CLAP against GLAP.

    python tools/bench/embed_compare.py --esc50 /data/ESC-50-master --models clap glap --out models.json

Both models embed every clip and the text "the sound of <class>" for the 50 classes. Two scores, both found
without anyone listening: zero-shot labelling (is the clip's own class the closest text?) and search (of the ten
clips closest to a class's text, how many belong to that class, which is what a person typing that word sees).
GLAP needs `pip install glap-model` (Apache 2.0) and downloads its weights from Hugging Face.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

SKILL = Path(__file__).resolve().parents[2] / 'skills' / 'audio-designer'
sys.path[:0] = [str(SKILL / 'scripts'), str(SKILL / 'tagging')]

BATCH = 16


def normalise(e):
    e = np.asarray(e, dtype=np.float32)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)


def clap_model():
    import audio_tag
    from audio_map import load_audio

    def audio(paths):
        return audio_tag.embed_audio([load_audio(p, sample_rate=48000, mono=True)[0] for p in paths])
    return audio, audio_tag.embed_text


def glap_model():
    import torch
    from glap_model import glap_inference
    from audio_map import load_audio
    model = glap_inference().eval()

    def audio(paths):
        ys = [load_audio(p, sample_rate=16000, mono=True)[0] for p in paths]
        n = max(len(y) for y in ys)
        batch = torch.tensor(np.stack([np.pad(y, (0, n - len(y))) for y in ys]), dtype=torch.float32)
        with torch.no_grad():
            return model.encode_audio(batch).cpu().numpy()

    def text(texts):
        with torch.no_grad():
            return model.encode_text(list(texts)).cpu().numpy()
    return audio, text


MODELS = {'clap': clap_model, 'glap': glap_model}
# Each model is asked in the words its authors used for zero-shot sound events (GLAP paper, Table 3).
PROMPTS = {'clap': 'the sound of {}', 'glap': 'The sound of {} can be heard.'}


def score(audio_vectors, text_vectors, labels, classes):
    """Zero-shot top-1/top-5 and search precision@10 (mean over classes)."""
    sims = audio_vectors @ text_vectors.T
    truth = np.array([classes.index(c) for c in labels])
    order = np.argsort(-sims, axis=1)
    top1 = float(np.mean(order[:, 0] == truth))
    top5 = float(np.mean([t in o[:5] for t, o in zip(truth, order)]))
    per_class = {}
    for k, c in enumerate(classes):
        best = np.argsort(-sims[:, k])[:10]
        per_class[c] = float(np.mean(truth[best] == k))
    return {'zero_shot_top1': round(top1, 3), 'zero_shot_top5': round(top5, 3),
            'search_precision_at_10': round(float(np.mean(list(per_class.values()))), 3),
            'worst_searches': dict(sorted(per_class.items(), key=lambda kv: kv[1])[:5])}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog='Example: python tools/bench/embed_compare.py --esc50 ESC-50-master --models clap glap',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--esc50', type=Path, required=True, help='an ESC-50 checkout (audio/ and meta/esc50.csv)')
    parser.add_argument('--models', nargs='+', default=['clap', 'glap'], choices=list(MODELS), help='models to compare')
    parser.add_argument('--limit', type=int, default=0, help='use only the first N clips (0: all 2000)')
    parser.add_argument('--out', type=Path, help='write the report as JSON')
    a = parser.parse_args()

    with (a.esc50 / 'meta' / 'esc50.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]
    paths = [a.esc50 / 'audio' / r['filename'] for r in rows]
    labels = [r['category'] for r in rows]
    classes = sorted(set(labels))

    report = {'clips': len(paths), 'classes': len(classes), 'models': {}}
    for name in a.models:
        try:
            audio, text = MODELS[name]()
        except Exception as e:  # a model that cannot load is reported, not fatal: the other still scores
            report['models'][name] = {'error': f'{type(e).__name__}: {e}'}
            print(f'{name}: could not load ({e})', file=sys.stderr)
            continue
        started = time.time()
        vectors = np.concatenate([audio(paths[i:i + BATCH]) for i in range(0, len(paths), BATCH)])
        seconds = time.time() - started
        texts = [PROMPTS[name].format(c.replace('_', ' ')) for c in classes]
        result = score(normalise(vectors), normalise(text(texts)), labels, classes)
        result['prompt'] = PROMPTS[name]
        result['seconds_per_clip'] = round(seconds / len(paths), 4)
        result['dimensions'] = int(vectors.shape[1])
        report['models'][name] = result
        print(f'{name}: {json.dumps(result)}', file=sys.stderr)
    if a.out:
        a.out.write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
