"""Say in plain words what a sound probably is, and how sure that is.

    python audio_identify.py FILE [FILE ...]                 # fresh: runs the tagger and CLAP on each file
    python audio_identify.py --root D:/lib "Pack/Door_03.wav"  # reuses the library's tags, fingerprints, measures
    python audio_identify.py --root D:/lib --json FILE ...
    python audio_identify.py --root D:/lib --all             # every file: writes AUDIO_IDENTITY.csv beside the tags
    python audio_identify.py check

Three independent readings are combined into one UCS category guess:
  audio  - the file's CLAP fingerprint against every UCS subcategory's authored prompts (zero-shot)
  labels - the tagger's AudioSet labels, through the authored UCS-to-AudioSet mapping
  name   - UCS words in the file name (never the folder)
"Sure" needs two readings to agree; one reading alone is "a guess". The verdict is a model's reading, not a
listen: the measured words (short, bright, loopable...) come from the audio itself and are exact.

--all saves one row per file in AUDIO_IDENTITY.csv. A category catalogue built afterwards
(tagging/recall_tags.py build) adds the sure and likely rows as an "identify" source, so a file named
"rec_0042.wav" can still turn up when you search for "door".
"""

import argparse
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tagging'))

import audio_describe  # noqa: E402
import ucs  # noqa: E402

UNHEARD_MIN = 0.2    # the tagger heard something at least this clearly...
UNHEARD_FACTOR = 0.3  # ...so an audio-only family it did not hear at all counts this much
SCALE = 100.0   # CLAP's similarity-to-logit scale: softmax over categories with it gives a relative share
TOP = 3
IDENTITY_FILE = 'AUDIO_IDENTITY.csv'
IDENTITY_FIELDS = ['relative_path', 'catid', 'category', 'subcategory', 'confidence', 'support', 'alternatives', 'also_heard',
                   'summary']


def category_vectors(taxonomy=None):
    """(catids, unit vectors): the mean CLAP text vector of each UCS subcategory's prompts, cached on disk."""
    from audio_search import text_vectors
    taxonomy = ucs.load_taxonomy() if taxonomy is None else taxonomy
    prompts, owner = [], []
    for n, row in enumerate(taxonomy):
        prompts += row['prompts']
        owner += [n] * len(row['prompts'])
    vectors = text_vectors(prompts)
    owner = np.array(owner)
    means = np.stack([vectors[owner == n].mean(axis=0) for n in range(len(taxonomy))])
    means /= np.linalg.norm(means, axis=1, keepdims=True) + 1e-12
    return [row['catid'] for row in taxonomy], means.astype('<f4')


def audio_reading(vector, catids, means):
    """{catid: share} for the top categories by CLAP similarity; empty without a fingerprint."""
    if vector is None or not np.any(vector):
        return {}
    sims = means @ vector
    logits = SCALE * (sims - sims.max())
    share = np.exp(logits) / np.exp(logits).sum()
    order = np.argsort(-share)[:8]
    return {catids[i]: float(share[i]) for i in order}


def audio_readings(vectors, catids, means, keep=8, chunk=4096):
    """audio_reading for many fingerprints at once (one matrix product per chunk); zero rows give {}."""
    out = []
    for start in range(0, len(vectors), chunk):
        block = np.asarray(vectors[start:start + chunk], dtype='<f4')
        sims = block @ means.T
        top = np.argpartition(-sims, min(keep, sims.shape[1] - 1), axis=1)[:, :keep]
        for row, vector, cols in zip(sims, block, top):
            if not np.any(vector):
                out.append({})
                continue
            logits = SCALE * (row - row.max())
            weights = np.exp(logits)
            share = weights / weights.sum()
            cols = cols[np.argsort(-share[cols])]
            out.append({catids[i]: float(share[i]) for i in cols})
    return out


MORE_MAPPINGS = Path(ucs.__file__).resolve().parent / 'audioset_more.json'


def more_mappings():
    """[(AudioSet label, catids, relation)] the tagger often outputs that the official UCS mapping leaves out
    ('Vacuum cleaner', 'Crowing, cock-a-doodle-doo', 'Fixed-wing aircraft, airplane'), from audioset_more.json."""
    if not MORE_MAPPINGS.exists():
        return []
    data = json.loads(MORE_MAPPINGS.read_text(encoding='utf-8'))
    return [(m['label'], m['catids'], m['relation']) for m in data['mappings']]


def label_index(taxonomy):
    """{AudioSet label: [(catid, weight, taxonomy position)]}: which subcategories each tagger label names."""
    index = {}
    for n, row in enumerate(taxonomy):
        weight = 1.0 if row.get('audioset_relation') == 'direct' else 0.7
        for label in row['audioset_labels']:
            index.setdefault(label, []).append((row['catid'], weight, n))
    where = {row['catid']: n for n, row in enumerate(taxonomy)}
    for label, catids, relation in more_mappings():
        have = {c for c, _, _ in index.get(label, ())}
        for cid in catids:
            if cid in where and cid not in have:
                index.setdefault(label, []).append((cid, 1.0 if relation == 'direct' else 0.7, where[cid]))
    return index


BROAD_LABEL = 6      # a tagger label naming more subcategories than this ('Vehicle', 'Mechanisms') is broad...
BROAD_FACTOR = 0.3   # ...and counts this much: it names a family, not which sound in it


def label_reading_fast(labels, index):
    out, order = {}, {}
    for label, value in labels.items():
        hits = index.get(label, ())
        broad = BROAD_FACTOR if len(hits) > BROAD_LABEL else 1.0
        for cid, weight, n in hits:
            out[cid] = max(out.get(cid, 0.0), value * weight * broad)
            order[cid] = n
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], order[kv[0]]))[:8])  # ties in taxonomy order


def label_reading(labels, taxonomy):
    """{catid: score}: the strongest tagger label each subcategory's mapping names (direct mappings count fully,
    approximate ones at 0.7)."""
    if not labels:
        return {}
    return label_reading_fast(labels, _label_index(taxonomy))


def heard_families(labels, taxonomy):
    """Every family any tagger label maps to, however many subcategories a broad label ('Vehicle') fills first."""
    index = _label_index(taxonomy)
    return {taxonomy[n]['category'] for label in labels for _, _, n in index.get(label, ())}


_ORDER = {}


def combine(audio, label, name, byid, heard=None):
    """Rank candidate subcategories and say how many readings back the winner."""
    candidates = set(audio) | set(label) | set(name)
    top_label = max(label.values(), default=0.0)
    label_families = {byid[c]['category'] for c in label} if heard is None else heard
    rows = []
    for cid in candidates:
        score = audio.get(cid, 0.0) + (0.8 * label.get(cid, 0.0) / top_label if top_label else 0.0) + (0.6 if cid in name else 0.0)
        if (top_label >= UNHEARD_MIN and cid not in label and cid not in name
                and byid[cid]['category'] not in label_families):
            # The audio reading alone, for a family the tagger did not hear at all while it heard something
            # clearly: on layered scenes this was the main source of wrong first answers (71% -> 85% right), and
            # it helps single sounds too (ESC-50 top1 63.8% -> 65.4% in replay of logged readings).
            score *= UNHEARD_FACTOR
        rows.append((score, cid))
    order = _ORDER.get(id(byid)) or _ORDER.setdefault(id(byid), {c: n for n, c in enumerate(byid)})
    rows.sort(key=lambda r: (-r[0], -audio.get(r[1], 0.0), order.get(r[1], 0)))  # ties: the audio, then taxonomy order
    if not rows:
        return []
    audio_top = set(list(audio)[:TOP])
    label_top = {c for c, v in label.items() if v >= 0.5 * top_label and v >= 0.2}
    out = []
    for score, cid in rows[:TOP]:
        row = byid[cid]
        family = row['category']
        support = []
        if cid in audio_top:
            support.append('audio')
        elif any(byid[c]['category'] == family for c in audio_top):
            support.append('audio (same family)')
        if cid in label_top:
            support.append('labels')
        elif any(byid[c]['category'] == family for c in label_top):
            support.append('labels (same family)')
        if cid in name:
            support.append('name')
        elif any(byid[c]['category'] == family for c in name):
            support.append('name (same family)')
        out.append({'catid': cid, 'category': row['category'].title(), 'subcategory': row['subcategory'].title(),
                    'explanation': row.get('explanation', ''), 'score': round(score, 3), 'support': support})
    return out


LAYER_MIN = 0.1     # a second sound must be heard at least this clearly by the tagger...
LAYER_SHARE = 0.2   # ...and at least this share of the strongest label
LAYER_VAGUE = 3     # a label that maps to more families than this ('Rub', 'Breaking') names no sound
GENERIC_LABELS = {  # labels that name a kind of sound, not a separate source
    'Music', 'Speech', 'Vehicle', 'Animal', 'Wood', 'Water', 'Liquid', 'Sound effect', 'Noise', 'Silence',
    'Domestic animals, pets', 'Wild animals', 'Livestock, farm animals, working animals', 'Mechanisms', 'Tools',
    'Inside, small room', 'Inside, large room or hall', 'Inside, public space', 'Outside, rural or natural',
    'Outside, urban or manmade', 'Pink noise', 'White noise', 'Environmental noise'}
_LABEL_INDEX = {}


def _label_index(taxonomy):
    key = id(taxonomy)
    if key not in _LABEL_INDEX:
        _LABEL_INDEX.clear()
        _LABEL_INDEX[key] = label_index(taxonomy)
    return _LABEL_INDEX[key]


def layers(candidates, labels, byid, taxonomy, keep=3):
    """Every separate sound heard, loudest first: the answer, then each other sound the tagger heard clearly.
    A tagger label is a separate sound when none of the families it maps to is already named, so rain with a
    dog barking gives [Rain, Dog] and a dog alone gives [Dog]. Ambience is a kind of recording, not a source,
    so a label is named by its source family when it has one ('Insect' is Animals > Insect, not Ambience)."""
    if not candidates:
        return []
    out = [{'catid': candidates[0]['catid'], 'category': candidates[0]['category'],
            'subcategory': candidates[0]['subcategory'], 'from': 'answer'}]
    index = _label_index(taxonomy)
    first = byid[candidates[0]['catid']]['category']
    seen = {first}
    families = {label: {byid[c]['category'] for c, _, _ in index.get(label, ())} for label in labels}
    for label, fams in families.items():  # the labels behind the answer are the answer, whatever else they map to
        if first in fams:
            seen |= fams
    top = max(labels.values(), default=0.0)
    for label, value in labels.items():
        fams = families[label]
        if (not fams or label in GENERIC_LABELS or len(fams) > LAYER_VAGUE or fams & seen
                or value < max(LAYER_MIN, LAYER_SHARE * top)):
            continue
        seen |= fams
        cid = min(index[label], key=lambda t: (byid[t[0]]['category'] == 'AMBIENCE', -t[1], t[2]))[0]
        out.append({'catid': cid, 'category': byid[cid]['category'].title(), 'subcategory': byid[cid]['subcategory'].title(),
                    'from': 'labels', 'label': label, 'score': round(value, 3)})
        if len(out) == keep:
            break
    return out


def confidence(best):
    if not best:
        return 'unknown'
    exact = [s for s in best['support'] if '(' not in s]
    family = [s for s in best['support'] if '(' in s]
    if len(exact) >= 2:
        return 'sure'
    if exact and family:
        return 'likely'
    return 'a guess'


def sentence(card):
    best = card['candidates'][0] if card['candidates'] else None
    parts = []
    status = card.get('recognition_status', 'recognised')
    if status != 'recognised':
        return f"Not identified: {status}."
    lead = {'sure': 'This is', 'likely': 'Most likely', 'a guess': 'Maybe', 'unknown': 'Unclear'}[card['confidence']]
    if best and card['confidence'] == 'likely':
        # Measured on ESC-50: likely is the right family 91% of the time, the right subcategory 13%.
        kinds = [best['subcategory']] + [c['subcategory'] for c in card['candidates'][1:]
                                         if c['category'] == best['category'] and c['subcategory'] != best['subcategory']]
        parts.append(f"Most likely {best['category']}, perhaps {' or '.join(kinds[:3])}.")
    elif best:
        what = f"{best['category']} > {best['subcategory']}"
        explanation = best['explanation'].split('. ')[0].rstrip('.')
        parts.append(f"{lead} {what}" + (f" ({explanation})" if explanation else '') + '.')
    also = card.get('layers', [])[1:]
    if also:
        parts.append('Also heard: ' + ', '.join(f"{c['category']} > {c['subcategory']}" for c in also) + '.')
    heard = ', '.join(list(card['labels'])[:3])
    if heard:
        parts.append(f"Heard as {heard}.")
    if card['words']:
        parts.append('Sounds ' + ', '.join(card['words']) + '.')
    if card.get('seconds'):
        parts.append(f"{card['seconds']:.2f} s.")
    if card['confidence'] in ('a guess', 'likely') and len(card['candidates']) > 1:
        others = ' or '.join(f"{c['category']} > {c['subcategory']}" for c in card['candidates'][1:])
        parts.append(f"Listen to check; it could also be {others}.")
    if card.get('speech', 0) >= 0.5:
        parts.append('Contains speech.')
    if card.get('music', 0) >= 0.5:
        parts.append('Musical.')
    return ' '.join(parts)


def card_for(path, labels, vector, measures, table_words, extra, catids, means, taxonomy, byid, audio=None, label=None):
    audio = audio_reading(vector, catids, means) if audio is None else audio
    label = label_reading(labels, taxonomy) if label is None else label
    try:
        name = ucs.weak_matches(path, taxonomy)
    except Exception:
        name = set()
    candidates = combine(audio, label, name, byid, heard_families(labels, taxonomy) if labels else None)
    card = {'path': str(path), 'candidates': candidates, 'labels': dict(list(labels.items())[:5]),
            'words': table_words, 'seconds': measures.get('sound_s') or extra.get('seconds'),
            'readings': {'audio': {k: round(v, 3) for k, v in list(audio.items())[:TOP]},
                         'labels': {k: round(v, 3) for k, v in list(label.items())[:TOP]},
                         'name': sorted(name)},
            **extra}
    card['confidence'] = confidence(candidates[0] if candidates else None)
    card['layers'] = layers(candidates, labels, byid, taxonomy)
    card['summary'] = sentence(card)
    return card


def fresh(paths, catids, means, taxonomy, byid):
    """Identify loose files: decode, tag, fingerprint and measure each one now."""
    from audio_tag import decode, embed_audio, recognition_status, summarise, tag_samples, CLAP_WINDOW
    cards = []
    for path in paths:
        try:
            y48, y16 = decode(path, 60)
        except Exception as exc:
            cards.append({'path': str(path), 'candidates': [], 'confidence': 'unknown', 'recognition_status': 'unreadable',
                          'error': str(exc), 'summary': f'Not identified: could not read the file ({exc}).'})
            continue
        status = recognition_status(y16, 16000)
        if status != 'recognised':
            cards.append({'path': str(path), 'candidates': [], 'confidence': 'unknown', 'recognition_status': status,
                          'summary': f'Not identified: {status}.'})
            continue
        tags = summarise(*tag_samples(y16, 16000))
        vector = embed_audio([y48[:48000 * CLAP_WINDOW]])[0]
        try:
            measures = audio_describe.describe_file(path)
            table = {k: np.array([audio_describe._float(measures.get(k))]) for k in audio_describe.FIELDS}
            table['centroid_pct'] = np.array([np.nan])  # a percentile needs a library
            words = audio_describe.words_for(table, 0)
        except Exception:
            measures, words = {}, []
        extra = {'speech': tags['speech'], 'music': tags['music'], 'recognition_status': 'recognised',
                 'seconds': round(len(y48) / 48000, 2)}
        cards.append(card_for(path, tags['labels'], vector, measures, words, extra, catids, means, taxonomy, byid))
    return cards


def from_library(root, wanted, catids, means, taxonomy, byid, index=None):
    """Identify library files from the saved tags, fingerprints and measures, without running a model on audio."""
    from audio_search import Index
    index = index or Index(root)
    where = {p: i for i, p in enumerate(index.paths)}
    descriptors = audio_describe.read_descriptors(root)
    cards = []
    for want in wanted:
        key = str(want).replace('\\', '/')
        try:
            key = Path(want).resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
        i = where.get(key)
        if i is None:
            matches = [p for p in index.paths if key.casefold() in p.casefold()]
            if len(matches) != 1:
                cards.append({'path': key, 'candidates': [], 'confidence': 'unknown', 'recognition_status': 'not found',
                              'summary': f'Not identified: {len(matches)} library files match "{key}".'})
                continue
            i = where[matches[0]]
        path = index.paths[i]
        status = index.status[i]
        if status != 'recognised':
            cards.append({'path': path, 'candidates': [], 'confidence': 'unknown', 'recognition_status': status,
                          'summary': f'Not identified: {status}.'})
            continue
        vector = index.audio[i] if index.rows[i] >= 0 else None
        measures = descriptors.get(path, {})
        words = index.words(i)
        extra = {'recognition_status': 'recognised', 'seconds': round(float(index.seconds[i]), 2),
                 'silence': float(index.silence[i])}
        cards.append(card_for(path, index.labels[i], vector, {k: audio_describe._float(v) for k, v in measures.items()
                                                                if k == 'sound_s'},
                              words, extra, catids, means, taxonomy, byid))
    return cards


def identify_all(root, index=None, progress=None):
    """One card per library file, from saved tags and fingerprints only: no model runs on audio."""
    from audio_search import Index
    index = index or Index(root)
    if 'recognised' not in index.status:  # nothing tagged yet: no need to load the text model
        return [{'path': p, 'candidates': [], 'confidence': 'unknown', 'recognition_status': st,
                 'summary': f'Not identified: {st}.'} for p, st in zip(index.paths, index.status)]
    taxonomy, byid, catids, means = _categories()
    labels_by = label_index(taxonomy)
    audio = audio_readings(index.audio, catids, means)
    cards = []
    for i, path in enumerate(index.paths):
        status = index.status[i]
        if status != 'recognised':
            cards.append({'path': path, 'candidates': [], 'confidence': 'unknown', 'recognition_status': status,
                          'summary': f'Not identified: {status}.'})
            continue
        extra = {'recognition_status': 'recognised', 'seconds': round(float(index.seconds[i]), 2)}
        cards.append(card_for(path, index.labels[i], None, {}, index.words(i), extra, catids, means, taxonomy, byid,
                              audio=audio[i] if index.rows[i] >= 0 else {},
                              label=label_reading_fast(index.labels[i], labels_by)))
        if progress and (i + 1) % 5000 == 0:
            progress(f'identified {i + 1} of {len(index.paths)}')
    return cards


def identity_rows(cards):
    rows = []
    for card in cards:
        best = card['candidates'][0] if card.get('candidates') else {}
        rows.append({'relative_path': card['path'], 'catid': best.get('catid', ''),
                     'category': best.get('category', ''), 'subcategory': best.get('subcategory', ''),
                     'confidence': card.get('confidence', 'unknown'), 'support': '+'.join(best.get('support', [])),
                     'alternatives': ' '.join(c['catid'] for c in card.get('candidates', [])[1:]),
                     'also_heard': ' '.join(c['catid'] for c in card.get('layers', [])[1:]),
                     'summary': card.get('summary', '')})
    return rows


def write_identity(root, cards, metadata_root=None):
    """Save AUDIO_IDENTITY.csv beside the library's tags (the same read-only fallback folder when there is one)."""
    from library_metadata import metadata_directory, write_csv_atomic
    folder = metadata_directory(root, metadata_root)
    path = Path(folder) / IDENTITY_FILE
    write_csv_atomic(path, IDENTITY_FIELDS, identity_rows(cards))
    return path


def read_identity(folder):
    """{relative_path: row} from AUDIO_IDENTITY.csv, or {} when the library has not been identified."""
    path = Path(folder) / IDENTITY_FILE
    if not path.exists():
        return {}
    with path.open(encoding='utf-8', newline='') as f:
        return {r['relative_path']: r for r in csv.DictReader(f)}


@lru_cache(maxsize=1)
def _categories():
    taxonomy = ucs.load_taxonomy()
    return (taxonomy, {r['catid']: r for r in taxonomy}, *category_vectors(taxonomy))


def identify_library(root, wanted, index=None):
    """Cards for library files; the search service calls this with its loaded index."""
    taxonomy, byid, catids, means = _categories()
    return from_library(root, wanted, catids, means, taxonomy, byid, index=index)


def check():
    """Combination logic on hand-made readings; needs no model."""
    taxonomy = ucs.load_taxonomy()
    byid = {r['catid']: r for r in taxonomy}
    doors = [r['catid'] for r in taxonomy if r['category'] == 'DOORS']
    other = next(r['catid'] for r in taxonomy if r['category'] == 'WATER')
    assert len(doors) >= 2, doors
    index = label_index(taxonomy)
    assert ('MACHAppl', 1.0) in [(c, w) for c, w, _ in index['Vacuum cleaner']], index.get('Vacuum cleaner')
    assert all(c in byid for _, catids, _ in more_mappings() for c in catids)
    # A broad label ('Vehicle', 15 subcategories) counts less than one naming the sound ('Fixed-wing aircraft').
    plane = label_reading({'Vehicle': 0.88, 'Fixed-wing aircraft, airplane': 0.79}, taxonomy)
    assert next(iter(plane)).startswith('AERO'), plane
    best = combine({}, plane, set(), byid)[0]['catid']
    assert best.startswith('AERO'), best
    a, b = doors[0], doors[1]
    # Audio and name agree: sure.
    c = combine({a: 0.6, other: 0.3}, {}, {a}, byid)
    assert c[0]['catid'] == a and confidence(c[0]) == 'sure', c
    # Audio alone: a guess, with alternatives offered.
    c = combine({a: 0.5, other: 0.4}, {}, set(), byid)
    assert confidence(c[0]) == 'a guess' and len(c) == 2, c
    # Same family across readings: likely.
    c = combine({a: 0.7, other: 0.2}, {b: 0.9}, set(), byid)
    assert c[0]['catid'] in (a, b) and confidence(c[0]) == 'likely', c
    # Label mapping finds the subcategories that name a label.
    door_row = next(r for r in taxonomy if r['audioset_labels'])
    lab = label_reading({door_row['audioset_labels'][0]: 0.8}, taxonomy)
    assert door_row['catid'] in lab, lab
    card = {'candidates': c, 'confidence': confidence(c[0]), 'labels': {'Door': 0.8}, 'words': ['short'],
            'seconds': 0.42, 'recognition_status': 'recognised'}
    text = sentence(card)
    assert text.startswith('Most likely') and 'Door' in text and '0.42 s' in text, text
    assert text.startswith('Most likely ' + c[0]['category'] + ', perhaps'), text
    assert sentence({'recognition_status': 'digital silence', 'candidates': []}).startswith('Not identified')
    # Layers: a second family heard clearly is named; the same family or a faint label is not.
    rain = next(r for r in byid.values() if r['catid'] == 'RAIN')
    rc = [{'catid': 'RAIN', 'category': 'Rain', 'subcategory': rain['subcategory'].title()}]
    got = layers(rc, {'Rain': 0.6, 'Dog': 0.4, 'Bark': 0.35, 'Music': 0.5, 'Rub': 0.4, 'Cough': 0.05}, byid, taxonomy)
    assert [x['catid'] for x in got] == ['RAIN', 'ANMLDog'], got
    assert [x['catid'] for x in layers(rc, {'Rain': 0.9, 'Rain on surface': 0.8}, byid, taxonomy)] == ['RAIN'], 'one sound'
    insect = layers(rc, {'Rain': 0.6, 'Insect': 0.3}, byid, taxonomy)
    assert [x['catid'] for x in insect] == ['RAIN', 'ANMLInsc'], 'named by its source, not as ambience'
    # An audio-only family the tagger did not hear at all loses to what it did hear.
    dog = 'ANMLDog'
    c2 = combine({other: 0.95, dog: 0.05}, {dog: 0.5}, set(), byid)
    assert c2[0]['catid'] == dog, c2
    card['layers'] = got
    assert 'Also heard: Animals > Dog' in sentence(card), sentence(card)
    # Zero-shot shares sum to at most one and keep order.
    means = np.eye(4, dtype='<f4')
    got = audio_reading(np.array([0.9, 0.1, 0, 0], '<f4'), list('wxyz'), means)
    assert list(got)[0] == 'w' and sum(got.values()) <= 1.0001, got
    assert audio_reading(None, list('wxyz'), means) == {}
    print('audio_identify check: PASS')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog='Example: python scripts/audio_identify.py --root D:/lib "Door_03"',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', nargs='*', help='audio files, or with --root library paths or a unique part of one; '
                                                 '"check" runs the self-test')
    parser.add_argument('--root', type=Path, help='a tagged library: reuse its tags, fingerprints and measures')
    parser.add_argument('--json', action='store_true', help='print every reading as JSON')
    parser.add_argument('--all', action='store_true',
                        help=f'with --root: identify every file and save {IDENTITY_FILE} (no model runs on audio)')
    a = parser.parse_args()
    if a.files == ['check']:
        return check()
    if a.all:
        if not a.root:
            parser.error('--all needs --root')
        import time
        started = time.time()
        cards = identify_all(a.root, progress=lambda m: print(m, file=sys.stderr, flush=True))
        path = write_identity(a.root, cards)
        counts = {}
        for card in cards:
            counts[card['confidence']] = counts.get(card['confidence'], 0) + 1
        print(f"{len(cards)} files in {time.time() - started:.1f} s: " +
              ', '.join(f'{counts.get(k, 0)} {k}' for k in ('sure', 'likely', 'a guess', 'unknown')))
        return print(f'Saved {path}')
    if not a.files:
        parser.error('give at least one file')
    if a.root:
        import search_service
        cards = search_service.ask({'command': 'identify', 'root': str(a.root.resolve()), 'paths': a.files})
        if cards is None:
            cards = identify_library(a.root, a.files)
    else:
        taxonomy, byid, catids, means = _categories()
        cards = fresh([Path(f) for f in a.files], catids, means, taxonomy, byid)
    if a.json:
        return print(json.dumps(cards, indent=1))
    for card in cards:
        print(f"{card['path']}\n  {card['summary']}")


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:  # a missing model is a setup problem: say how to fix it, without a traceback
        if type(exc).__name__ != 'ModelsMissing':
            raise
        print(exc, file=sys.stderr)
        sys.exit(2)
