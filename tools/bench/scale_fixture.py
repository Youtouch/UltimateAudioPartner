"""Write a large fake but well-formed library, to time boot and search without running any model.

python tools/bench/scale_fixture.py OUT --files 35000

Every file is a real 50 ms WAV (so stat, hashing and path checks behave as in a real library), and every
index beside it (tags, CLAP fingerprints, ledger, descriptors, vocabulary tags, groups, waveform cache) has
the layout the tagging pass writes. The values are random: use it for timing, never for quality.
"""
import argparse
import csv
import hashlib
import json
import struct
import sys
import wave
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[2] / 'skills/audio-designer/scripts'
sys.path.insert(0, str(SCRIPTS))
import audio_describe  # noqa: E402
import audio_visuals  # noqa: E402
import sfx_groups  # noqa: E402
from library_metadata import LEDGER_FIELDS  # noqa: E402
from audio_tag import FIELDS as TAG_FIELDS  # noqa: E402

LABELS = ['Speech', 'Music', 'Rain', 'Wind', 'Thunder', 'Footsteps', 'Door', 'Knock', 'Click', 'Glass',
          'Explosion', 'Gunshot, gunfire', 'Dog', 'Bird', 'Water', 'Engine', 'Vehicle', 'Bell', 'Beep, bleep',
          'Whoosh, swoosh, swish', 'Crack', 'Thump, thud', 'Silence', 'Insect', 'Applause', 'Laughter']
WORDS = ['click', 'button', 'swoosh', 'impact', 'hit', 'rain', 'wind', 'door', 'footstep', 'gravel', 'wood',
         'metal', 'glass', 'explosion', 'laser', 'coin', 'pickup', 'ui', 'menu', 'ambience', 'forest', 'city',
         'creature', 'growl', 'magic', 'spell', 'water', 'splash', 'engine', 'car', 'bell', 'alarm', 'whoosh']
TAGS = ['click', 'ui', 'footstep', 'impact', 'rain', 'wind', 'door', 'explosion', 'water', 'magic', 'ambience']


def tiny_wav(path, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    samples = (rng.standard_normal(2400) * 3000).astype('<i2')
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(samples.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('out', type=Path)
    parser.add_argument('--files', type=int, default=35000)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    paths = []
    for i in range(args.files):
        pack = f'Pack{i % 60:02d}'
        word = WORDS[rng.integers(len(WORDS))]
        other = WORDS[rng.integers(len(WORDS))]
        paths.append(f'{pack}/{word.title()}/{word}_{other}_{i:05d}.wav')
    vectors = rng.standard_normal((len(paths), 512)).astype('<f4')
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors.tofile(root / 'AUDIO_TAGS_clap.f32')
    (root / 'AUDIO_TAGS_clap.json').write_text(json.dumps({'padding': 'pad', 'window_s': 10, 'rows': len(paths)}))
    tags, ledger, described, vocab, groups = [], [], [], [], []
    cache = root / audio_visuals.CACHE
    cache.mkdir(exist_ok=True)
    for i, rel in enumerate(paths):
        tiny_wav(root / rel, i)
        stat = (root / rel).stat()
        seconds = float(rng.choice([0.2, 0.5, 1.2, 3.0, 12.0, 60.0]))
        top = rng.choice(len(LABELS), 4, replace=False)
        scores = sorted(rng.random(4), reverse=True)
        top_labels = '; '.join(f'{LABELS[k]} {s:.2f}' for k, s in zip(top, scores))
        timeline = ' | '.join(f'{t}-{t + 10}: {LABELS[top[0]]} {scores[0]:.2f}; {LABELS[top[1]]} {scores[1]:.2f}'
                              for t in range(0, min(60, int(seconds) + 1), 10))
        tags.append({'relative_path': rel, 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
                     'seconds_tagged': min(seconds, 60), 'speech': f'{rng.random() * .1:.3f}',
                     'music': f'{rng.random() * .1:.3f}', 'silence': f'{rng.random() * .1:.3f}',
                     'top_labels': top_labels, 'timeline': timeline, 'clap_row': i, 'tagger': 'ced-base',
                     'recognition_status': 'recognised', 'error': ''})
        ledger.append({'relative_path': rel, 'pack': rel.split('/')[0], 'duration_seconds': seconds,
                       'sample_rate': 48000, 'channels': 1, 'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns})
        d = dict.fromkeys(audio_describe.FIELDS, '')
        d.update(relative_path=rel, size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, duration_s=seconds,
                 lead_silence_s=0.01, tail_silence_s=0.02, sound_s=seconds - .03, analysed_s=seconds, channels=1,
                 sample_rate=48000, true_peak_dbtp=round(-rng.random() * 12, 2), sample_peak_dbfs=-1,
                 crest_db=round(6 + rng.random() * 14, 2), lufs_integrated=round(-30 + rng.random() * 20, 2),
                 lufs_short_max=round(-28 + rng.random() * 20, 2), lufs_momentary_max=round(-26 + rng.random() * 20, 2),
                 attack_ms=round(rng.random() * 80, 1), decay_ms=round(rng.random() * 900, 1),
                 centroid_hz=round(300 + rng.random() * 6000), rolloff_hz=round(800 + rng.random() * 12000),
                 flatness=round(rng.random() * .5, 3), low_share=round(rng.random(), 3), pitch_hz='',
                 onsets=int(rng.integers(1, 6)), loop_ready=int(rng.random() > .8), clipped_runs=0, describer='v1')
        described.append(d)
        for tag in rng.choice(TAGS, 2, replace=False):
            vocab.append({'relative_path': rel, 'tag': tag, 'name': '1', 'label': 'x' if rng.random() > .5 else '',
                          'audio': '0.31' if rng.random() > .5 else '', 'sources': 'name', 'tagger': 'ced-base',
                          'built_at': '2026-12-14'})
        groups.append({'relative_path': rel, 'duplicate_of': '', 'duplicate_set': '',
                       'variation_set': f'v{i // 8}', 'variation_size': 8})
        peaks = np.round(rng.random(audio_visuals.BINS), 6).tolist()
        stamp = {'size_bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'version': audio_visuals.VERSION,
                 'source_stamp': f'{audio_visuals.VERSION}:{stat.st_size}:{stat.st_mtime_ns}'}
        body = {'duration_s': seconds, 'peaks': peaks, 'sample_peak': 0.5, 'true_peak_dbtp': -6.0,
                'match_lufs': -20.0, 'match_basis': 'short-term 3 s', **stamp, 'path': rel}
        name = hashlib.sha256(rel.encode('utf-8')).hexdigest()
        (cache / (name + '.json')).write_text(json.dumps(body, separators=(',', ':')), encoding='utf-8')

    def write(name, fields, rows):
        with (root / name).open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    write('AUDIO_TAGS.csv', TAG_FIELDS, tags)
    write('AUDIO_LEDGER_files.csv', LEDGER_FIELDS, ledger)
    write('AUDIO_DESCRIPTORS.csv', audio_describe.FIELDS, described)
    write('AUDIO_VOCAB_TAGS.csv', list(vocab[0]), vocab)
    write('AUDIO_GROUPS.csv', sfx_groups.FIELDS, groups)
    # Name vectors as the names pass would cache them, so timing runs never need the text model.
    import audio_search
    real = audio_search.Index._name_vectors
    audio_search.Index._name_vectors = lambda self: np.zeros((len(self.names), 512), '<f4')
    names = sorted(set(audio_search.Index(root).names))
    audio_search.Index._name_vectors = real
    fake = rng.standard_normal((len(names), 512)).astype('<f4')
    fake /= np.linalg.norm(fake, axis=1, keepdims=True)
    np.savez(root / 'AUDIO_NAMES_clap.npz', names=np.array(names), vectors=fake)
    print(f'{len(paths)} files in {root}')


if __name__ == '__main__':
    main()
