"""Score sound identification against a labelled dataset, with file names hidden.

    python tools/bench/identify_bench.py --esc50 /data/ESC-50-master            # meta/esc50.csv + audio/
    python tools/bench/identify_bench.py --folders /data/my_labelled_sounds     # one sub-folder per class
    python tools/bench/identify_bench.py --esc50 /data/ESC-50-master --limit 10 --out report.json

Each class name is resolved to its UCS subcategories (classes with none are skipped and listed). Every file is
identified from its audio only, then the report gives, for the combined verdict and for each reading alone:
  top-1 / top-3: the expected UCS subcategory is the first / among the first three guesses
  family:        the first guess is in the right UCS category (DOORS, RAIN...)
and how often a "sure" verdict is right, which is what a non-audio user relies on. Each file is also identified under a
misleading name taken from another class in a different family ("Dog 03.wav" on a door knock), to show the audio
outweighs a wrong name. A CLAP zero-shot score over the
dataset's own class names checks that the right models are installed (published ESC-50 results for LAION CLAP are
around 90%). Runs offline from the tool's models folder.
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SKILL = Path(__file__).resolve().parents[2] / 'skills' / 'audio-designer'
sys.path[:0] = [str(SKILL / 'scripts'), str(SKILL / 'tagging')]

import audio_identify  # noqa: E402
import ucs  # noqa: E402


def esc50(root):
    with (Path(root) / 'meta' / 'esc50.csv').open(newline='', encoding='utf-8') as f:
        return [(Path(root) / 'audio' / r['filename'], r['category']) for r in csv.DictReader(f)]


def folders(root):
    audio = {'.wav', '.flac', '.mp3', '.ogg', '.aif', '.aiff'}
    return [(p, p.parent.name) for p in sorted(Path(root).rglob('*')) if p.suffix.lower() in audio and p.parent != Path(root)]


def expected(classes, taxonomy):
    """class -> set of UCS CatIDs its name resolves to (empty when it has none)."""
    return {c: set(ucs.resolve_query(c.replace('_', ' ').replace('-', ' '), taxonomy, loose=True)['catids']) for c in classes}


def score(rows, key):
    hit1 = hit3 = fam = 0
    for r in rows:
        guesses = r[key]
        hit1 += bool(guesses) and guesses[0] in r['want']
        hit3 += bool(set(guesses[:3]) & r['want'])
        fam += bool(guesses) and r['family'].get(guesses[0], '') in r['want_families']
    n = max(1, len(rows))
    return {'top1': round(hit1 / n, 3), 'top3': round(hit3 / n, 3), 'family': round(fam / n, 3)}


def compare_prompts(kept, taxonomy, want):
    """Print to stderr identify's scores with each way of wording the CLAP prompts, on the same audio."""
    import prompt_sets
    vectors = {name: audio_identify.category_vectors(t) for name, t in prompt_sets.variants(taxonomy).items()}
    print(json.dumps({'prompt_sets': prompt_sets.score(kept, taxonomy, vectors, want)}, indent=1), file=sys.stderr)


def mapping_gaps():
    """Print to stderr the tagger labels no UCS subcategory maps, and extra mappings naming no tagger label."""
    from audio_tag import label_names
    names = label_names()
    names = set(names.values() if isinstance(names, dict) else names)
    index = audio_identify.label_index(ucs.load_taxonomy())
    extra = {label for label, _, _ in audio_identify.more_mappings()}
    print(json.dumps({'mapping_gaps': {'tagger_labels': len(names), 'unmapped': sorted(names - set(index)),
                                       'extra_not_a_tagger_label': sorted(extra - names)}}), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog='Example: python tools/bench/identify_bench.py --esc50 ESC-50-master --limit 5',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--esc50', type=Path, help='an ESC-50 checkout (meta/esc50.csv and audio/)')
    source.add_argument('--folders', type=Path, help='a folder with one sub-folder of sounds per class')
    parser.add_argument('--limit', type=int, default=0, help='files per class (0 = all)')
    parser.add_argument('--out', type=Path, help='write the full report as JSON')
    a = parser.parse_args()

    from audio_tag import decode, embed_audio, embed_text, recognition_status, summarise, tag_samples, CLAP_WINDOW
    mapping_gaps()
    items = esc50(a.esc50) if a.esc50 else folders(a.folders)
    if a.limit:
        seen = Counter()
        items = [(p, c) for p, c in items if (seen.update([c]) or seen[c] <= a.limit)]
    taxonomy = ucs.load_taxonomy()
    byid = {r['catid']: r for r in taxonomy}
    family = {cid: r['category'] for cid, r in byid.items()}
    classes = sorted({c for _, c in items})
    want = expected(classes, taxonomy)
    skipped = [c for c in classes if not want[c]]
    catids, means = audio_identify.category_vectors(taxonomy)
    fams = {c: {family[x] for x in want[c]} for c in classes}
    decoys = {}
    for i, c in enumerate(classes):  # the next class, in name order, whose family differs: fixed, so runs compare
        others = classes[i + 1:] + classes[:i]
        decoys[c] = next((o for o in others if want[o] and not fams[o] & fams[c]), c)
    class_vectors = embed_text([f'the sound of {c.replace("_", " ")}' for c in classes])

    rows, started, kept = [], time.time(), []
    for n, (path, cls) in enumerate(items, 1):
        t0 = time.time()
        y48, y16 = decode(path, 60)
        if recognition_status(y16, 16000) != 'recognised':
            continue
        tags = summarise(*tag_samples(y16, 16000))
        vector = embed_audio([y48[:48000 * CLAP_WINDOW]])[0]
        zero_shot = classes[int(np.argmax(class_vectors @ vector))]
        if want[cls]:
            # The name reading sees a neutral name: identification must come from the audio.
            card = audio_identify.card_for('clip.wav', tags['labels'], vector, {}, [], {'recognition_status': 'recognised'},
                                           catids, means, taxonomy, byid)
            readings = card['readings']
            kept.append((vector, tags['labels'], cls))
            decoy = decoys[cls]
            wrong = audio_identify.card_for(f'{decoy.replace("_", " ").title()} 03.wav', tags['labels'], vector, {}, [],
                                            {'recognition_status': 'recognised'}, catids, means, taxonomy, byid)
            wrong_first = wrong['candidates'][0]['catid'] if wrong['candidates'] else ''
            rows.append({'path': str(path), 'class': cls, 'want': want[cls],
                         'want_families': {family[c] for c in want[cls]}, 'family': family,
                         'combined': [c['catid'] for c in card['candidates']],
                         'audio': list(audio_identify.audio_reading(vector, catids, means))[:3],
                         'labels': list(audio_identify.label_reading(tags['labels'], taxonomy))[:3],
                         'tagger': {k: round(v, 3) for k, v in list(tags['labels'].items())[:10]},
                         'audio_reading': {k: round(v, 3) for k, v in list(readings['audio'].items())},
                         'confidence': card['confidence'], 'zero_shot_ok': zero_shot == cls,
                         'decoy': decoy, 'wrong_name': [c['catid'] for c in wrong['candidates']],
                         'wrong_name_confidence': wrong['confidence'],
                         'fooled': family.get(wrong_first, '') in {family[c] for c in want[decoy]},
                         'seconds': time.time() - t0})
        else:
            rows.append({'class': cls, 'zero_shot_ok': zero_shot == cls, 'skipped': True})
        if n % 50 == 0:
            print(f'{n}/{len(items)} files, {time.time() - started:.0f} s', file=sys.stderr)

    compare_prompts(kept, taxonomy, lambda c: set(want[c]))
    scored = [r for r in rows if not r.get('skipped')]
    by_conf = defaultdict(list)
    for r in scored:
        by_conf[r['confidence']].append(r)
    report = {
        'files': len(rows), 'scored_files': len(scored), 'classes': len(classes),
        'classes_without_ucs_match': skipped,
        'clap_zero_shot_over_classes': round(np.mean([r['zero_shot_ok'] for r in rows]) if rows else 0, 3),
        'combined': score(scored, 'combined'), 'audio_only': score(scored, 'audio'), 'labels_only': score(scored, 'labels'),
        'wrong_name': {**score(scored, 'wrong_name'),
                       'fooled_by_the_name': round(float(np.mean([r['fooled'] for r in scored])) if scored else 0, 3),
                       'sure_and_fooled': round(float(np.mean([r['fooled'] and r['wrong_name_confidence'] == 'sure'
                                                               for r in scored])) if scored else 0, 3)},
        'by_confidence': {k: {'files': len(v), **score(v, 'combined')} for k, v in sorted(by_conf.items())},
        'seconds_per_file': round(float(np.mean([r['seconds'] for r in scored])) if scored else 0, 3),
        'per_class_top3': {c: score([r for r in scored if r['class'] == c], 'combined')['top3']
                           for c in classes if want[c]},
    }
    text = json.dumps(report, indent=1)
    if a.out:
        a.out.write_text(json.dumps({**report, 'rows': [{k: (sorted(v) if isinstance(v, set) else v)
                                                         for k, v in r.items() if k != 'family'} for r in rows]},
                                    indent=1), encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
