"""Push identification and search with layered scenes and long descriptions, with file names hidden.

    python tools/bench/scene_bench.py build --esc50 ESC-50-master --out scenes --count 300
    python tools/bench/scene_bench.py identify --scenes scenes --out scene-identify.json
    python tools/bench/scene_bench.py search --scenes scenes --out scene-search.json   # scenes/audio must be tagged

`build` mixes ESC-50 clips into 8-second scenes: one continuous bed (rain, wind, an engine...) under one or two
events (a dog barking, a door knock...), each from a different UCS family, and writes a long description of each
scene ("steady rain on a roof, with a dog barking and then a door being knocked"). Files are named scene_0001.wav,
so nothing can be read from the name.

`identify` checks that every layer is heard, not only the loudest: for each scene, how many of its sources appear
among the identified families, whether the first answer is one of them, and how many answers name something
that is not there.

`search` runs each long description against the whole scene library. Other scenes share some of the sources,
so a search that reads only one part of the description ranks them as high as the right one. It reports how
often the right scene is first or in the top five, and how many of the top five contain every source asked for.
"""

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

SKILL = Path(__file__).resolve().parents[2] / 'skills' / 'audio-designer'
sys.path[:0] = [str(SKILL / 'scripts'), str(SKILL / 'tagging')]

import ucs  # noqa: E402

SR = 48000
SECONDS = 8.0

# Continuous sounds that can sit under a scene, with how a person would describe them.
BEDS = {
    'rain': ['steady rain', 'rain falling on a roof', 'heavy rain'],
    'sea_waves': ['waves breaking on a beach', 'the sea washing on the shore'],
    'crackling_fire': ['a crackling campfire', 'a fire crackling in a fireplace'],
    'crickets': ['crickets chirping at night', 'a field of crickets'],
    'insects': ['insects buzzing', 'a swarm of flies buzzing'],
    'wind': ['strong wind blowing', 'a howling wind'],
    'chirping_birds': ['birds singing in the trees', 'morning birdsong'],
    'engine': ['an engine idling', 'a running car engine'],
    'train': ['a passing train', 'a train rolling on the tracks'],
    'helicopter': ['a helicopter flying overhead', 'helicopter rotor noise'],
    'vacuum_cleaner': ['a vacuum cleaner running', 'someone vacuuming'],
    'washing_machine': ['a washing machine spinning', 'a washing machine running'],
    'airplane': ['an airplane flying over', 'a jet passing overhead'],
    'pouring_water': ['water pouring into a glass', 'water being poured'],
    'clock_tick': ['a clock ticking', 'the steady tick of a clock'],
    'keyboard_typing': ['someone typing on a keyboard', 'fast keyboard typing'],
    'chainsaw': ['a chainsaw cutting wood', 'a chainsaw running'],
    'thunderstorm': ['a thunderstorm', 'thunder rumbling in a storm'],
}

# Shorter sounds that happen on top.
EVENTS = {
    'dog': ['a dog barking', 'a dog barks a few times'],
    'rooster': ['a rooster crowing', 'a rooster crows'],
    'pig': ['a pig grunting', 'pigs oinking'],
    'cow': ['a cow mooing', 'a cow moos'],
    'frog': ['a frog croaking', 'frogs croaking'],
    'cat': ['a cat meowing', 'a cat meows'],
    'hen': ['a hen clucking', 'chickens clucking'],
    'sheep': ['a sheep bleating', 'sheep baaing'],
    'crow': ['a crow cawing', 'crows cawing'],
    'water_drops': ['water dripping', 'drops of water falling'],
    'toilet_flush': ['a toilet flushing', 'a toilet being flushed'],
    'crying_baby': ['a baby crying', 'an infant crying'],
    'sneezing': ['someone sneezing', 'a person sneezes'],
    'clapping': ['people clapping', 'a round of applause'],
    'coughing': ['someone coughing', 'a man coughs'],
    'footsteps': ['footsteps walking', 'someone walking by'],
    'laughing': ['someone laughing', 'a person laughs'],
    'door_wood_knock': ['knocking on a wooden door', 'a knock at the door'],
    'mouse_click': ['a mouse clicking', 'computer mouse clicks'],
    'door_wood_creaks': ['a wooden door creaking', 'a creaky door opening'],
    'can_opening': ['a can being opened', 'a soda can popping open'],
    'clock_alarm': ['an alarm clock ringing', 'an alarm going off'],
    'glass_breaking': ['glass breaking', 'a window shattering'],
    'siren': ['a siren wailing', 'an emergency siren'],
    'car_horn': ['a car horn honking', 'a car honks'],
    'church_bells': ['church bells ringing', 'a bell tolling'],
    'fireworks': ['fireworks exploding', 'fireworks going off'],
    'hand_saw': ['someone sawing wood by hand', 'a hand saw cutting'],
}

JOIN_2 = ['{bed}, with {e1}', '{e1} over {bed}', '{bed} in the background, and {e1}',
          '{e1}, with {bed} behind it']
JOIN_3 = ['{bed}, with {e1} and {e2}', '{e1} and {e2} over {bed}',
          '{bed} in the background, then {e1}, and later {e2}', '{e1}, {e2}, and {bed} throughout']


def esc50(root):
    with (Path(root) / 'meta' / 'esc50.csv').open(newline='', encoding='utf-8') as f:
        return [(Path(root) / 'audio' / r['filename'], r['category']) for r in csv.DictReader(f)]


def load(path):
    from audio_map import load_audio
    y, _ = load_audio(path, sample_rate=SR, mono=True)
    return np.asarray(y, dtype=np.float32)


def active(y, frame=2400):
    """The part of an ESC-50 clip that holds sound (clips are zero-padded to 5 s)."""
    if not len(y):
        return y
    energy = np.sqrt(np.convolve(y ** 2, np.ones(frame) / frame, mode='same'))
    on = np.flatnonzero(energy > 0.05 * energy.max())
    return y[on[0]:on[-1] + 1] if len(on) else y


def rms(y):
    return float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0


def families(cls, taxonomy, byid):
    cids = ucs.resolve_query(cls.replace('_', ' '), taxonomy, loose=True)['catids']
    return set(cids), {byid[c]['category'] for c in cids}


def build(a):
    rng = random.Random(a.seed)
    taxonomy = ucs.load_taxonomy()
    byid = {r['catid']: r for r in taxonomy}
    clips = defaultdict(list)
    for path, cls in esc50(a.esc50):
        clips[cls].append(path)
    fam = {c: families(c, taxonomy, byid) for c in clips}
    beds = [c for c in BEDS if c in clips and fam[c][0]]
    events = [c for c in EVENTS if c in clips and fam[c][0]]
    out = a.out / 'audio'
    out.mkdir(parents=True, exist_ok=True)
    rows, n, tries = [], 0, 0
    import soundfile as sf
    while n < a.scenes and tries < a.scenes * 20:
        tries += 1
        layers = 2 if n < a.scenes // 2 else 3
        bed = rng.choice(beds)
        picked = []
        for e in rng.sample(events, len(events)):
            if all(not (fam[e][1] & fam[o][1]) for o in [bed] + picked):
                picked.append(e)
            if len(picked) == layers - 1:
                break
        if len(picked) < layers - 1:
            continue
        n += 1
        length = int(SR * SECONDS)
        base = active(load(rng.choice(clips[bed])))
        if not len(base) or rms(base) == 0:
            n -= 1
            continue
        reps = int(np.ceil(length / len(base)))
        mix = np.tile(base, reps)[:length] * (0.08 / rms(base))
        slots = np.linspace(0.3, SECONDS - 2.5, len(picked)) if len(picked) > 1 else [rng.uniform(0.5, SECONDS - 3)]
        for e, start in zip(picked, slots):
            y = active(load(rng.choice(clips[e])))[:int(SR * 3)]
            if not len(y) or rms(y) == 0:
                continue
            at = int(SR * (start + rng.uniform(-0.2, 0.2)))
            at = max(0, min(at, length - len(y)))
            mix[at:at + len(y)] += y * (0.16 / rms(y))
        mix *= 0.89 / max(1e-6, float(np.max(np.abs(mix))))
        name = f'scene_{n:04d}.wav'
        sf.write(out / name, mix, SR, subtype='PCM_16')
        words = {'bed': rng.choice(BEDS[bed]), 'e1': rng.choice(EVENTS[picked[0]])}
        if len(picked) > 1:
            words['e2'] = rng.choice(EVENTS[picked[1]])
        description = rng.choice(JOIN_3 if len(picked) > 1 else JOIN_2).format(**words)
        description = description[0].upper() + description[1:]
        rows.append({'filename': name, 'sources': ' '.join([bed] + picked), 'description': description})
    (a.out / 'meta').mkdir(parents=True, exist_ok=True)
    with (a.out / 'meta' / 'scenes.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['filename', 'sources', 'description'])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({'scenes': len(rows), 'two_layers': sum(len(r['sources'].split()) == 2 for r in rows),
                      'three_layers': sum(len(r['sources'].split()) == 3 for r in rows), 'folder': str(a.out)}))


def scenes(root):
    with (Path(root) / 'meta' / 'scenes.csv').open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def identify(a):
    import audio_identify
    from audio_tag import decode, embed_audio, summarise, tag_samples, CLAP_WINDOW
    taxonomy = ucs.load_taxonomy()
    byid = {r['catid']: r for r in taxonomy}
    catids, means = audio_identify.category_vectors(taxonomy)
    rows, started = [], time.time()
    for s in scenes(a.scenes):
        sources = s['sources'].split()
        want = {c: families(c, taxonomy, byid)[1] for c in sources}
        y48, y16 = decode(a.scenes / 'audio' / s['filename'], 60)
        tags = summarise(*tag_samples(y16, 16000))
        vector = embed_audio([y48[:48000 * CLAP_WINDOW]])[0]
        card = audio_identify.card_for('clip.wav', tags['labels'], vector, {}, [], {'recognition_status': 'recognised'},
                                       catids, means, taxonomy, byid)
        answers = [c['category'].upper() for c in card['candidates']]
        layers = [c['category'].upper() for c in card.get('layers', [])] or answers[:1]
        label_fams = [byid[c]['category'] for c in audio_identify.label_reading(tags['labels'], taxonomy)]
        allowed = set().union(*want.values())
        rows.append({
            'scene': s['filename'], 'sources': sources,
            'first_right': bool(answers) and answers[0] in allowed,
            'found_top5': sum(bool(set(answers[:5]) & f) for f in want.values()),
            'found_layers': sum(bool(set(layers) & f) for f in want.values()),
            'found_labels': sum(bool(set(label_fams[:8]) & f) for f in want.values()),
            'layers_named': len(layers), 'layers_wrong': sum(f not in allowed for f in layers),
            'answers': answers[:5], 'layers': layers, 'summary': card.get('summary', ''),
            'tagger': {k: round(v, 2) for k, v in list(tags['labels'].items())[:8]},
            'label_reading': {k: round(v, 3) for k, v in list(card['readings']['labels'].items())[:8]},
            'audio_reading': {k: round(v, 3) for k, v in list(card['readings']['audio'].items())[:5]},
        })
    total = sum(len(r['sources']) for r in rows)

    def share(key, of=None):
        return round(sum(r[key] for r in rows) / max(1, of if of is not None else len(rows)), 3)
    named = sum(r['layers_named'] for r in rows)
    report = {
        'scenes': len(rows), 'sources': total,
        'first_answer_is_a_source': share('first_right'),
        'sources_heard_in_top5': share('found_top5', total),
        'sources_named_as_layers': share('found_layers', total),
        'layers_named_that_are_not_there': round(sum(r['layers_wrong'] for r in rows) / max(1, named), 3),
        'scenes_with_every_layer_named': round(sum(r['found_layers'] == len(r['sources']) for r in rows) / max(1, len(rows)), 3),
        'sources_in_tagger_labels': share('found_labels', total),
        'by_layers': {n: {'scenes': len(v), 'sources_named_as_layers':
                          round(sum(r['found_layers'] for r in v) / max(1, n * len(v)), 3)}
                      for n, v in sorted(_group(rows, lambda r: len(r['sources'])).items())},
        'seconds_per_scene': round((time.time() - started) / max(1, len(rows)), 2),
    }
    _write(a.out, report, rows)


def _group(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return out


def _write(out, report, rows):
    if out:
        out.write_text(json.dumps({**report, 'rows': rows}, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))


def search(a):
    from audio_search import Index
    index = Index(a.scenes / 'audio')
    truth = {s['filename']: set(s['sources'].split()) for s in scenes(a.scenes)}
    variants = {'off': ('off', 60, 1.0), 'label_sum_1': ('label_sum', 60, 1.0), 'label_sum_1.5': ('label_sum', 60, 1.5),
                'label_sum_2': ('label_sum', 60, 2.0), 'label_sum_3': ('label_sum', 60, 3.0),
                'label_sum_2_k20': ('label_sum', 20, 2.0)}
    compare = {}
    for label, (mode, k, weight) in variants.items():  # the same queries under each way of combining parts
        index.part_mode, index.part_k, index.part_weight = mode, k, weight
        ranks = []
        for s in scenes(a.scenes):
            names = [Path(r['path']).name for r in index.find(s['description'], 20)[0]]
            ranks.append(names.index(s['filename']) + 1 if s['filename'] in names else None)
        n = max(1, len(ranks))
        compare[label] = {'first': round(sum(r == 1 for r in ranks) / n, 3),
                          'top5': round(sum(bool(r) and r <= 5 for r in ranks) / n, 3),
                          'top20': round(sum(bool(r) for r in ranks) / n, 3),
                          'mrr': round(sum(1 / r for r in ranks if r) / n, 3)}
    print(json.dumps({'part_combining': compare}, indent=1), file=sys.stderr)
    index.part_mode, index.part_k, index.part_weight = Index.part_mode, Index.part_k, Index.part_weight
    rows, started = [], time.time()
    for s in scenes(a.scenes):
        want = set(s['sources'].split())
        results, _ = index.find(s['description'], 20)
        names = [Path(r['path']).name for r in results]
        rank = names.index(s['filename']) + 1 if s['filename'] in names else None
        top5 = [truth.get(n, set()) for n in names[:5]]
        rows.append({'scene': s['filename'], 'description': s['description'], 'rank': rank,
                     'top5_with_every_source': sum(want <= t for t in top5),
                     'top5_with_some_source': sum(bool(want & t) for t in top5),
                     'top5': names[:5], 'parts': index._parts(index.parse(s['description'])[0])})
    n = max(1, len(rows))
    report = {
        'queries': len(rows),
        'right_scene_first': round(sum(r['rank'] == 1 for r in rows) / n, 3),
        'right_scene_in_top5': round(sum(bool(r['rank']) and r['rank'] <= 5 for r in rows) / n, 3),
        'right_scene_in_top20': round(sum(bool(r['rank']) for r in rows) / n, 3),
        'top5_results_with_every_source': round(sum(r['top5_with_every_source'] for r in rows) / (5 * n), 3),
        'top5_results_with_some_source': round(sum(r['top5_with_some_source'] for r in rows) / (5 * n), 3),
        'mean_reciprocal_rank': round(sum(1 / r['rank'] for r in rows if r['rank']) / n, 3),
        'seconds_per_query': round((time.time() - started) / n, 3),
    }
    _write(a.out, report, rows)


def _pick_rows(root, index, briefs, truth):
    import audio_pick
    rows = []
    for s in briefs:
        want = set(s['sources'].split())
        got = audio_pick.pick(root, s['description'], count=1, index=index)
        first = got['picks'][0] if got['picks'] else None
        name = Path(first['path']).name if first else None
        held = truth.get(name, set())
        rows.append({'scene': s['filename'], 'description': s['description'], 'pick': name,
                     'confidence': first['confidence'] if first else None,
                     'every': bool(first) and want <= held, 'some': bool(want & held), 'exact': name == s['filename'],
                     'reasons': first.get('reasons', []) if first else [],
                     'why_none': [p for e in got.get('rejected', [])[:3] for p in e['problems']] if not first else [],
                     'verdict': got.get('verdict')})
    return rows


def _pick_report(rows):
    n = max(1, len(rows))
    by = defaultdict(list)
    for r in rows:
        by[r['confidence']].append(r)
    why = defaultdict(int)
    for r in rows:
        for p in r['why_none']:
            why[p.split(' (')[0].split('"')[0].strip() or p] += 1
    return {'briefs': len(rows), 'pick_holds_every_sound': round(sum(r['every'] for r in rows) / n, 3),
            'pick_holds_some_sound': round(sum(r['some'] for r in rows) / n, 3),
            'pick_is_the_scene_described': round(sum(r['exact'] for r in rows) / n, 3),
            'no_pick': round(sum(r['pick'] is None for r in rows) / n, 3),
            'by_confidence': {str(k): {'picks': len(v), 'every': round(sum(r['every'] for r in v) / len(v), 3),
                                       'exact': round(sum(r['exact'] for r in v) / len(v), 3)}
                              for k, v in by.items()},
            'why_no_pick': dict(sorted(why.items(), key=lambda kv: -kv[1])[:8])}


def picks(a):
    """Each long description as a brief for one automatic pick: does the pick hold every sound it names?"""
    import audio_pick
    from audio_search import Index
    root = a.scenes / 'audio'
    index = Index(root)
    briefs = list(scenes(a.scenes))
    truth = {s['filename']: set(s['sources'].split()) for s in briefs}
    default = audio_pick.LAYER_MODE
    compare = {}
    for mode in ('strict', 'soft'):  # how layered briefs are checked, on the same scenes (printed to stderr)
        if mode == default:
            continue
        audio_pick.LAYER_MODE = mode
        try:
            compare[mode] = {k: v for k, v in _pick_report(_pick_rows(root, index, briefs, truth)).items()
                             if k != 'why_no_pick'}
        finally:
            audio_pick.LAYER_MODE = default
    started = time.time()
    rows = _pick_rows(root, index, briefs, truth)
    report = _pick_report(rows)
    report['seconds_per_brief'] = round((time.time() - started) / max(1, len(rows)), 3)
    compare[default] = {k: v for k, v in report.items() if k != 'why_no_pick'}
    print(json.dumps({'layer_modes': compare}, indent=1), file=sys.stderr)
    _write(a.out, report, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog='Example: python tools/bench/scene_bench.py build --esc50 ESC-50-master --out scenes',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cmd', choices=['build', 'identify', 'search', 'picks'],
                        help='build makes the scenes; identify, search and picks score them')
    parser.add_argument('--esc50', type=Path, help='build: an ESC-50 checkout (meta/esc50.csv and audio/)')
    parser.add_argument('--scenes', type=Path, help='identify, search: the folder build wrote')
    parser.add_argument('--out', type=Path, help='build: the folder to write; identify, search: the JSON report')
    parser.add_argument('--count', type=int, default=300, dest='scenes_count', help='build: number of scenes')
    parser.add_argument('--seed', type=int, default=1, help='build: random seed, so the scenes are the same each run')
    a = parser.parse_args()
    if a.cmd == 'build':
        if not (a.esc50 and a.out):
            parser.error('build needs --esc50 and --out')
        a.scenes = a.scenes_count
        return build(a)
    if not a.scenes:
        parser.error(f'{a.cmd} needs --scenes')
    return {'identify': identify, 'search': search, 'picks': picks}[a.cmd](a)


if __name__ == '__main__':
    main()
