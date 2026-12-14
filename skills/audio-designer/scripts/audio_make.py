"""Make what the library lacks from what it has: a seamless loop from a sound that does not loop, and
variations of a one-shot so a game never plays the same file twice in a row. Every result is measured and
checked by machine (seam, level, clipping, distinctness), so nobody has to listen.

    python audio_make.py loop --root D:/MySounds --file "Rain/Rain Medium 03.wav" --out D:/Made
    python audio_make.py loop --root D:/MySounds --file "Wind/Wind Gusts.wav" --out D:/Made --seconds 20
    python audio_make.py vary --root D:/MySounds --file "Foley/Footstep Gravel 01.wav" --out D:/Made --count 5
    python audio_make.py check

loop: trims silence, keeps --seconds (default: all of it) of the steadiest part, and crossfades its end into its
start with equal-power curves, so the last sample leads into the first. The result passes the same seam check
as the library's "loopable" word, or the report says why not (a one-shot with a strong hit cannot loop).
vary: pitch shifts spread over +/- --semitones (default 2), small tone tilts and level steps, each matched to
the original's peak level. Each variation is measured: no clipping, peak at or under -1 dBTP, and no two
variations alike (their tone must differ by at least 0.5 dB on average across 40 bands). Originals are only read; --out must be outside the library.
"""

import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np

import audio_describe
from audio_map import load_audio
from library_metadata import relative_path

CEILING_DBTP = -1.0
MAX_CROSSFADE_S = 2.0
SAME_DB = 0.5  # band levels within this mean difference (dB): the two sound the same


def _source(root, file, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    if out == root or out.is_relative_to(root):
        raise ValueError('Choose an output folder outside the library: made sounds must not mix with the originals')
    path = Path(file)
    path = (path if path.is_absolute() else root / relative_path(str(file))).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(f'not a file in the library: {file}')
    y, sr = load_audio(path)
    if not len(y):
        raise ValueError(f'{file}: empty audio')
    out.mkdir(parents=True, exist_ok=True)
    return path, relative_path(path.relative_to(root)), y, sr, out


def _write(path, y, sr):
    import soundfile as sf
    sf.write(path, np.clip(y, -1, 1).astype('float32'), sr, subtype='PCM_24')


def _free(out, stem, suffix):
    """A file name in `out` that does not exist yet: never overwrite earlier results."""
    target, n = out / f'{stem}{suffix}.wav', 1
    while target.exists():
        n += 1
        target = out / f'{stem}{suffix}_{n}.wav'
    return target


def _ceiling(y):
    """Lower the level only if the true peak is over the ceiling."""
    tp = audio_describe.true_peak(y)
    return y * 10 ** ((CEILING_DBTP - tp) / 20) if tp > CEILING_DBTP else y


def steadiest(mono, sr, length):
    """Start of the `length`-sample window whose short-term level varies least (avoids the attack and the fade)."""
    if length >= len(mono):
        return 0
    block = max(1, int(0.1 * sr))
    levels = np.array([np.sqrt(np.mean(mono[i:i + block] ** 2) + 1e-12) for i in range(0, len(mono) - block + 1, block)])
    db = 20 * np.log10(levels)
    span = max(1, length // block)
    starts = range(0, len(db) - span + 1)
    best = min(starts, key=lambda s: float(np.std(db[s:s + span])) - 0.01 * float(np.mean(db[s:s + span])))
    return min(best * block, len(mono) - length)


def make_loop(y, sr, seconds=None, crossfade=None):
    """(loop samples, crossfade seconds). y is frames x channels, already trimmed."""
    n = len(y)
    length = n if not seconds else min(n, int(seconds * sr))
    start = steadiest(y.mean(axis=1), sr, length)
    body = y[start:start + length]
    x = int((crossfade or min(MAX_CROSSFADE_S, 0.25 * length / sr)) * sr)
    x = max(1, min(x, length // 2))
    t = np.linspace(0, np.pi / 2, x)[:, None]
    out = body[x:].copy()
    out[-x:] = body[-x:] * np.cos(t) + body[:x] * np.sin(t)  # equal power: steady for noise-like beds
    return out, x / sr


def loop(root, file, out, seconds=None, crossfade=None):
    path, rel, y, sr, out = _source(root, file, out)
    mono = y.mean(axis=1)
    points = audio_describe.trim_points(mono, float(np.abs(y).max()))
    if points is None:
        raise ValueError(f'{rel}: silent, nothing to loop')
    y = y[points[0]:points[1] + 1]
    report = {'source': rel, 'ok': False, 'problems': []}
    if len(y) < 2 * sr:
        report['problems'].append(f'only {len(y) / sr:.2f} s of sound: too short to make a loop (needs 2 s)')
        return report
    made, fade = make_loop(y, sr, seconds, crossfade)
    made = _ceiling(made)
    measured = audio_describe.measure(made, sr)
    report.update(seconds=round(len(made) / sr, 3), crossfade_s=round(fade, 3), loop_ready=measured['loop_ready'],
                  true_peak_dbtp=measured['true_peak_dbtp'], lufs_integrated=measured['lufs_integrated'])
    # The seam the player hears: the end running straight into the start, measured as one continuous sound.
    twice = audio_describe.measure(np.concatenate([made, made]), sr)
    jump = _seam_jump(made)
    report['seam_jump'] = round(jump, 2)
    if not measured['loop_ready']:
        report['problems'].append('the seam check fails: start and end still differ in level or tone '
                                  '(a sound with a strong hit or a fade cannot loop)')
    if jump > 4:
        report['problems'].append(f'the jump at the seam is {jump:.1f} times the sound\'s usual sample step')
    if twice['clipped_runs']:
        report['problems'].append('clips')
    if report['problems']:
        return report
    target = _free(out, Path(rel).stem.replace(' ', '_'), '_loop')
    _write(target, made, sr)
    report.update(ok=True, file=str(target))
    return report


def _seam_jump(y):
    mono = y.mean(axis=1)
    step = float(np.median(np.abs(np.diff(mono)))) + 1e-9
    return float(abs(mono[0] - mono[-1])) / step


def _pitch_shift(y, ratio):
    """Resample so playback is `ratio` times higher (and shorter), like a sampler's pitch knob."""
    from fractions import Fraction
    from scipy.signal import resample_poly
    f = Fraction(ratio).limit_denominator(200)
    g = gcd(f.numerator, f.denominator)
    return resample_poly(y, f.denominator // g, f.numerator // g, axis=0)


def _tilt(y, sr, db):
    """A gentle tone tilt: `db` more (or less) top end above about 2 kHz, via a one-pole split."""
    a = np.exp(-2 * np.pi * 2000 / sr)
    from scipy.signal import lfilter
    low = lfilter([1 - a], [1, -a], y, axis=0)
    return low + (y - low) * 10 ** (db / 20)


def _profile(y, sr):
    """Relative level (dB) of 40 log-spaced bands over the first 2 s: a fingerprint of the tone, not the level."""
    mono = y.mean(axis=1)[:int(2 * sr)]
    power = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), n=8192)) ** 2
    edges = np.unique(np.geomspace(4, len(power) - 1, 41).astype(int))
    bands = np.add.reduceat(power, edges)[:-1]
    return 10 * np.log10(bands / (bands.sum() + 1e-20) + 1e-12)


def variations(root, file, out, count=4, semitones=2.0, seed=0):
    path, rel, y, sr, out = _source(root, file, out)
    if not 1 <= count <= 12:
        raise ValueError('count must be 1 to 12')
    rng = np.random.default_rng(seed)
    source_peak = min(audio_describe.true_peak(y), CEILING_DBTP)
    shifts = np.linspace(-semitones, semitones, count + 1) if count > 1 else np.array([semitones / 2, 0])
    shifts = [float(s) for s in shifts if abs(s) > 1e-6][:count]  # never a plain copy at 0 semitones
    while len(shifts) < count:
        shifts.append(float(rng.uniform(-semitones, semitones)))
    made, profiles = [], [_profile(y, sr)]
    for i, shift in enumerate(shifts):
        v = _pitch_shift(y, 2 ** (shift / 12))
        v = _tilt(v, sr, float(rng.uniform(-2, 2)))
        v = v * 10 ** ((source_peak - audio_describe.true_peak(v)) / 20)  # same peak level as the original
        v = v * 10 ** (float(rng.uniform(-1, 0)) / 20)
        m = audio_describe.measure(v, sr)
        problems = []
        if m['clipped_runs']:
            problems.append('clips')
        if m['true_peak_dbtp'] is not None and m['true_peak_dbtp'] > CEILING_DBTP + 0.05:
            problems.append(f'peak {m["true_peak_dbtp"]} dBTP over {CEILING_DBTP}')
        p = _profile(v, sr)
        differs = min(float(np.mean(np.abs(p - q))) for q in profiles)
        if differs < SAME_DB:
            problems.append('sounds the same as the original or another variation')
        entry = {'semitones': round(shift, 2), 'seconds': round(len(v) / sr, 3), 'true_peak_dbtp': m['true_peak_dbtp'],
                 'differs_db': round(differs, 2), 'ok': not problems, 'problems': problems}
        if not problems:
            target = _free(out, Path(rel).stem.replace(' ', '_'), f'_var_{i + 1:02d}')
            _write(target, v, sr)
            entry['file'] = str(target)
            profiles.append(p)
        made.append(entry)
    ok = sum(e['ok'] for e in made)
    return {'source': rel, 'variations': made, 'ok': ok == count,
            'verdict': f'{ok} of {count} variations made and checked'}


def check():
    import tempfile
    import soundfile as sf
    sr = 44100
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / 'lib', Path(tmp) / 'made'
        root.mkdir()
        # A rain-like bed with a fade in and out: does not loop as is, loops after the crossfade.
        from scipy.signal import lfilter
        bed = lfilter([1], [1, -0.6], rng.standard_normal(sr * 8)) * 0.1
        bed *= np.minimum(1, np.minimum(np.arange(len(bed)), np.arange(len(bed))[::-1]) / sr)
        sf.write(root / 'rain.wav', np.stack([bed, bed * 0.9], 1).astype('float32'), sr)
        assert audio_describe.measure(bed, sr)['loop_ready'] == 0
        r = loop(root, 'rain.wav', out)
        assert r['ok'] and r['loop_ready'] == 1 and r['seam_jump'] <= 4, r
        y, _ = sf.read(r['file'], always_2d=True)
        assert audio_describe.measure(y, sr)['loop_ready'] == 1 and y.shape[1] == 2
        r = loop(root, 'rain.wav', out, seconds=4)
        assert r['ok'] and abs(r['seconds'] - 3) < 0.05, r  # 4 s window minus a 1 s crossfade
        # A single hit cannot loop: the report says so and writes nothing.
        t = np.arange(int(3 * sr)) / sr
        hit = 0.8 * np.sin(2 * np.pi * 300 * t) * np.exp(-t / 0.2)
        sf.write(root / 'hit.wav', hit.astype('float32'), sr)
        r = loop(root, 'hit.wav', out)
        assert not r['ok'] and r['problems'] and 'file' not in r, r
        # Variations: distinct, at the original's peak level, never clipping, files written.
        t = np.arange(int(0.4 * sr)) / sr
        step = (rng.standard_normal(len(t)) * np.exp(-t / 0.05) * 0.5 + 0.3 * np.sin(2 * np.pi * 180 * t) * np.exp(-t / 0.08))
        sf.write(root / 'step.wav', step.astype('float32'), sr)
        v = variations(root, 'step.wav', out, count=5)
        assert v['ok'] and len(v['variations']) == 5, v
        assert sorted(e['semitones'] for e in v['variations']) == [-2.0, -1.2, -0.4, 0.4, 1.2], v
        assert all(Path(e['file']).exists() and e['true_peak_dbtp'] <= CEILING_DBTP + 0.05 for e in v['variations'])
        assert len({e['file'] for e in v['variations']}) == 5
        tiny = variations(root, 'step.wav', out, count=2, semitones=0.02)
        assert not tiny['ok'] and any('same' in ' '.join(e['problems']) for e in tiny['variations']), tiny
        try:
            loop(root, 'rain.wav', root / 'inside')
            raise AssertionError('an output folder inside the library must be refused')
        except ValueError:
            pass
        try:
            variations(root, '../etc/passwd', out)
            raise AssertionError('a path outside the library must be refused')
        except FileNotFoundError:
            pass
    print('PASS audio_make check: crossfaded loop passes the seam check, a hit is refused, 5 distinct variations '
          'at the source peak, outputs outside the library only')


def main():
    parser = argparse.ArgumentParser(
        description='Make a seamless loop or game variations from a library sound, checked by machine.',
        epilog='Example: python scripts/audio_make.py loop --root MySounds --file "Rain/Rain 03.wav" --out Made',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('cmd', choices=['loop', 'vary', 'check'],
                        help='loop makes a seamless loop, vary makes variations, check runs synthetic checks')
    parser.add_argument('--root', type=Path, help='folder containing the audio library')
    parser.add_argument('--file', help='the sound to work from, relative to --root or absolute')
    parser.add_argument('--out', type=Path, help='output folder outside the library')
    parser.add_argument('--seconds', type=float, help='loop: length of the section to loop (default: all the sound)')
    parser.add_argument('--crossfade', type=float, help='loop: crossfade seconds (default: a quarter, at most 2 s)')
    parser.add_argument('--count', type=int, default=4, help='vary: number of variations (1 to 12)')
    parser.add_argument('--semitones', type=float, default=2.0, help='vary: widest pitch shift either way')
    a = parser.parse_args()
    if a.cmd == 'check':
        return check()
    if not (a.root and a.file and a.out):
        parser.error('--root, --file and --out are required')
    if a.cmd == 'loop':
        result = loop(a.root, a.file, a.out, a.seconds, a.crossfade)
    else:
        result = variations(a.root, a.file, a.out, a.count, a.semitones)
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
