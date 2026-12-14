"""Score automatic picks against a labelled dataset: does a "high confidence" pick really match the brief?

    python tools/bench/pick_bench.py --esc50 /data/ESC-50-master --out picks.json

The dataset's audio folder must already be a tagged library (audio_tag.py tag, audio_describe.py describe,
audio_identify.py --all, recall_tags.py build). For every class whose name resolves to a UCS category, the class
name is the brief ("door wood knock", "rain"); each pick is right when its file belongs to that class. ESC-50 file
names are numbers, so a pick cannot lean on its name. The report compares checked picks with the plain search's
first results, and gives how often each confidence level is right: the number an agent relies on when nobody
listens.
"""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

SKILL = Path(__file__).resolve().parents[2] / 'skills' / 'audio-designer'
sys.path[:0] = [str(SKILL / 'scripts'), str(SKILL / 'tagging')]

import audio_pick  # noqa: E402
import ucs  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog='Example: python tools/bench/pick_bench.py --esc50 ESC-50-master',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--esc50', type=Path, required=True, help='an ESC-50 checkout whose audio/ folder is tagged')
    parser.add_argument('--count', type=int, default=3, help='picks per brief (default 3)')
    parser.add_argument('--out', type=Path, help='write the full report as JSON')
    a = parser.parse_args()

    from audio_search import Index
    lib = a.esc50 / 'audio'
    with (a.esc50 / 'meta' / 'esc50.csv').open(newline='', encoding='utf-8') as f:
        truth = {r['filename']: r['category'] for r in csv.DictReader(f)}
    taxonomy = ucs.load_taxonomy()
    classes = sorted(set(truth.values()))
    briefs = {c: c.replace('_', ' ').replace('-', ' ') for c in classes}
    briefs = {c: b for c, b in briefs.items() if ucs.resolve_query(b, taxonomy, loose=True)['catids']}
    index = Index(lib)
    level = defaultdict(lambda: [0, 0])
    rows, started = [], time.time()
    search_hits = search_total = 0
    for cls, brief in briefs.items():
        t0 = time.time()
        result = audio_pick.pick(lib, brief, count=a.count, index=index)
        plain, _ = index.find(brief, a.count)
        search_hits += sum(truth.get(Path(r['path']).name) == cls for r in plain)
        search_total += len(plain)
        picks = []
        for p in result['picks']:
            ok = truth.get(Path(p['path']).name) == cls
            level[p['confidence']][0] += ok
            level[p['confidence']][1] += 1
            picks.append({'path': p['path'], 'confidence': p['confidence'], 'right': ok,
                          'actual': truth.get(Path(p['path']).name)})
        rows.append({'class': cls, 'brief': brief, 'ready': result['ready'], 'picks': picks,
                     'rejected': result['rejected_total'], 'seconds': round(time.time() - t0, 2)})
    picked = sum(v[1] for v in level.values())
    report = {
        'briefs': len(rows), 'classes_without_ucs_match': sorted(set(classes) - set(briefs)),
        'picks': picked,
        'picks_right': round(sum(v[0] for v in level.values()) / max(1, picked), 3),
        'plain_search_right': round(search_hits / max(1, search_total), 3),
        'by_confidence': {k: {'picks': v[1], 'right': round(v[0] / max(1, v[1]), 3)}
                          for k, v in sorted(level.items(), key=lambda kv: -audio_pick.LEVEL[kv[0]])},
        'briefs_ready': sum(r['ready'] for r in rows),
        'briefs_without_pick': [r['class'] for r in rows if not r['picks']],
        'seconds_per_brief': round(sum(r['seconds'] for r in rows) / max(1, len(rows)), 2),
        'total_seconds': round(time.time() - started, 1),
    }
    if a.out:
        a.out.write_text(json.dumps({**report, 'rows': rows}, indent=1), encoding='utf-8')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
