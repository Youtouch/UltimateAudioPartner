"""Pick sounds for a brief and check each pick, with no listening step.

    python audio_pick.py --root D:/lib "short wooden door slam"
    python audio_pick.py --root D:/lib "rain loop" --count 3 --min-seconds 5 --loop
    python audio_pick.py --root D:/lib "laser shot" --avoid cartoon --json
    python audio_pick.py --root D:/lib --list cues.txt                 # a scene or cue list, one brief per line
    python audio_pick.py check

Each candidate from the ranked search is re-identified and measured, then checked against the brief:
  category - what identify says it is, against the UCS category the brief names (when it names one)
  audio    - how highly the file's own sound ranks for the brief's words (CLAP), not just its name
  words    - the plain words of the brief that can be measured (short, bright, loopable...)
  length, loop, avoid - the limits you give
  quality  - audible (loudest moment above -55 LUFS), no clipping above 0 dBTP, readable
  variety  - with --count above 1, no two picks are copies or near-copies of each other
Sounds a person rejected in the browser are never picked. Picks that fail a check are dropped with the reason; when too few pass, the search is retried with the
category's own descriptions. Every pick carries a confidence (high, medium, low) and the reasons for it, so an
agent can deliver without a person listening. Listening stays useful as a final polish, never a required step.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tagging'))

import audio_describe  # noqa: E402
import ucs  # noqa: E402

POOL = 60            # candidates read per query
AUDIO_AGREES = 25    # the file's own sound ranks in the top N for the brief: the audio matches the words
NEAR_COPY = 0.985    # CLAP cosine above which two picks are near-copies
QUIET = -55.0        # loudest 0.4 s below this (LUFS): nearly inaudible
LEVEL = {'high': 2, 'medium': 1, 'low': 0}
# Layered briefs ("rain, with a dog barking"). 'soft': any sound the brief names counts as the asked category, and a
# file where some named sounds were heard but a quieter one was not stays a candidate at lower confidence (the
# tagger misses about half the quiet layers in a mix). 'strict': every named sound must be heard.
LAYER_MODE = 'soft'


def wanted(brief, taxonomy, aliases=None):
    """(catids the brief names, their parent categories, plain-language label)."""
    resolved = ucs.resolve_query(brief, taxonomy, aliases or {}, loose=True)
    catids = set(resolved.get('catids') or [])
    byid = {r['catid']: r for r in taxonomy}
    return catids, {byid[c]['category'] for c in catids if c in byid}, resolved.get('label', '')


def category_check(card, want, families, byid):
    """('exact' | 'family' | 'alternative' | 'other' | 'none', what identify said)."""
    candidates = card.get('candidates') or []
    if not candidates:
        return 'none', 'not identified'
    best = candidates[0]
    said = f"{best['category']} > {best['subcategory']}"
    if not want:
        return 'none', said
    if best['catid'] in want:
        return 'exact', said
    if byid[best['catid']]['category'] in families:
        return 'family', said
    if any(c['catid'] in want for c in candidates[1:]):
        return 'alternative', said
    return 'other', said


def grade(c, want, families, byid, need):
    """One candidate against the brief: {'passed', 'confidence', 'reasons', 'problems'}.

    c: path, recognition_status, seconds, loudest (LUFS), peak (dBTP), words, failed_words, audio_rank, card.
    need: min_seconds, max_seconds, loop, avoid (lowercase words)."""
    reasons, problems = [], []
    if c.get('recognition_status', 'recognised') != 'recognised':
        problems.append(f"not usable: {c['recognition_status']}")
    card = c.get('card') or {}
    identity = card.get('confidence', 'unknown')
    match, said = category_check(card, want, families, byid)
    if match == 'exact':
        reasons.append(f'identified as {said} ({identity}), the category asked for')
    elif match == 'family':
        reasons.append(f'identified as {said} ({identity}), same family as asked')
    elif match == 'alternative':
        reasons.append(f'identified as {said}, with the asked category as its second reading')
    elif match == 'other':
        if identity in ('sure', 'likely'):
            problems.append(f'identified as {said} ({identity}), not the category asked for')
        else:
            reasons.append(f'identity unclear (a guess: {said})')
    elif said != 'not identified':
        reasons.append(f'identified as {said} ({identity})')
    missing = []
    if need.get('parts'):
        # A layered brief ("rain, with a dog barking"): every sound it names must be heard, not only the first.
        heard = {byid[x['catid']]['category'] for x in card.get('layers') or [] if x.get('catid') in byid}
        heard |= {byid[x['catid']]['category'] for x in (card.get('candidates') or [])[:3] if x.get('catid') in byid}
        named = [(text, fams) for text, fams in need['parts'] if fams]
        missing = [text for text, fams in named if not fams & heard]
        if LAYER_MODE == 'soft' and len(named) > 1 and len(missing) < len(named):
            for text in missing:
                reasons.append(f'"{text}" was not clearly heard in it; listen for it')
        else:
            for text in missing:
                problems.append(f'"{text}" was not heard in it')
        if named and not missing:
            reasons.append('every sound the brief names was heard: ' + '; '.join(t for t, _ in named))
    rank = c.get('audio_rank')
    audio_agrees = rank is not None and rank <= AUDIO_AGREES
    if audio_agrees:
        reasons.append(f'its sound ranks #{rank} in the library for the brief')
    for word in c.get('failed_words') or []:
        problems.append(f'not {word} as asked')
    seconds = c.get('seconds') or 0.0
    if need.get('min_seconds') and seconds < need['min_seconds']:
        problems.append(f'{seconds:.2f} s, shorter than {need["min_seconds"]:g} s')
    if need.get('max_seconds') and seconds > need['max_seconds']:
        problems.append(f'{seconds:.2f} s, longer than {need["max_seconds"]:g} s')
    if need.get('loop') and 'loopable' not in (c.get('words') or []):
        problems.append('not measured as loopable')
    loudest = c.get('loudest')
    if loudest is not None and np.isfinite(loudest) and loudest < QUIET:
        problems.append(f'nearly inaudible (loudest {loudest:.0f} LUFS)')
    peak = c.get('peak')
    if peak is not None and np.isfinite(peak) and peak > 0.0:
        problems.append(f'clips ({peak:+.1f} dBTP)')
    text = (c.get('path', '') + ' ' + card.get('summary', '')).lower()
    for word in need.get('avoid') or []:
        if word and word in text:
            problems.append(f'mentions "{word}", which the brief avoids')
    if match == 'exact' and (identity == 'sure' or (identity == 'likely' and audio_agrees)):
        level = 'high'    # two readings agree on the asked category
    elif match in ('exact', 'family') or (audio_agrees and match in ('alternative', 'none')):
        level = 'medium'  # one reading on the category, or the sound itself matches the words
    else:
        level = 'low'
    if missing and not problems:
        # A named sound was not heard: listen before using it. On 300 layered scenes, picks missing a sound held
        # every named sound 25% of the time against 86% for picks where all were heard, so they rank last.
        level = 'low'
    return {'passed': not problems, 'confidence': level, 'reasons': reasons, 'problems': problems,
            'parts_heard': len(need.get('parts') or []) - len(missing)}


def _candidate(index, i, result, filters, identity):
    import audio_identify  # noqa: F401
    table = index.table
    failed = []
    if filters and table is not None:
        failed = [w for w in filters if not audio_describe.word_mask(w, table)[i]]
    peak = float(table['true_peak_dbtp'][i]) if table is not None and 'true_peak_dbtp' in table else None
    loudest = float(table['lufs_momentary_max'][i]) if table is not None and 'lufs_momentary_max' in table else None
    audio = (result.get('evidence') or {}).get('audio') or {}
    return {'path': index.paths[i], 'recognition_status': index.status[i], 'seconds': float(index.seconds[i]),
            'loudest': loudest, 'peak': peak, 'words': index.words(i), 'failed_words': failed,
            'audio_rank': audio.get('rank'), 'search_score': result.get('score', 0.0), 'card': identity}


def pick(root, brief, count=1, min_seconds=None, max_seconds=None, loop=False, avoid=(), exclude=(), index=None):
    """Checked picks for a brief: {'picks', 'rejected', 'rounds', 'verdict', ...}. No model runs on audio."""
    import audio_identify
    from audio_search import Index
    root = Path(root)
    index = index or Index(root)
    taxonomy, byid, catids, means = audio_identify._categories()
    want, families, label = wanted(brief, taxonomy, ucs.read_aliases(root))
    need = {'min_seconds': min_seconds, 'max_seconds': max_seconds, 'loop': bool(loop),
            'avoid': [w.strip().lower() for w in avoid if w and w.strip()]}
    text, filters = index.parse(brief)
    parts = [(p, wanted(p, taxonomy)[0]) for p in index._parts(text)]
    need['parts'] = [(p, {byid[c]['category'] for c in ids if c in byid}) for p, ids in parts]
    if LAYER_MODE == 'soft' and len(parts) > 1:  # each named sound is a category the brief asks for
        want = set(want).union(*(ids for _, ids in parts))
        families = {byid[c]['category'] for c in want if c in byid}
    where = {p: i for i, p in enumerate(index.paths)}
    skip = {str(p).replace('\\', '/') for p in exclude} | rejected_by_user(index.metadata_root)
    groups = {}
    if (index.metadata_root / 'AUDIO_GROUPS.csv').exists():
        with (index.metadata_root / 'AUDIO_GROUPS.csv').open(encoding='utf-8', newline='') as f:
            groups = {r['relative_path']: r.get('duplicate_set') or '' for r in csv.DictReader(f)}
    queries = [brief]
    for cid in sorted(want)[:4]:  # retry with the category's own descriptions, keeping the measured words
        queries += [' '.join([p] + filters) for p in byid[cid]['prompts'][:2]]
    seen, graded, picks, rounds, copies = set(), [], [], [], {}
    for n, query in enumerate(queries):
        if len(picks) >= count and all(p['confidence'] != 'low' for p in picks):
            break  # enough picks that two readings back; otherwise keep looking with the category's descriptions
        results, _ = index.find(query, POOL)
        fresh = [r for r in results if r['path'] not in seen and r['path'] not in skip]
        seen.update(r['path'] for r in fresh)
        cards = audio_identify.from_library(root, [r['path'] for r in fresh], catids, means, taxonomy, byid,
                                            index=index) if fresh else []
        passed_here = 0
        for r, card in zip(fresh, cards):
            i = where[r['path']]
            c = _candidate(index, i, r, filters, card)
            g = grade(c, want, families, byid, need)
            graded.append({'path': c['path'], 'confidence': g['confidence'], 'reasons': g['reasons'],
                           'problems': g['problems'], 'seconds': round(c['seconds'], 2), 'words': c['words'],
                           'identity': card.get('summary', ''), 'round': n + 1, '_score': c['search_score'], '_i': i,
                           '_heard': g['parts_heard']})
            passed_here += not g['problems']
        rounds.append({'query': query, 'read': len(fresh), 'passed': passed_here})
        # Best first: confidence, then the earliest round and the search's own ranking; no copies of a pick.
        picks, copies = [], {}
        for e in sorted((e for e in graded if not e['problems']),
                        key=lambda e: (-LEVEL[e['confidence']], -e['_heard'], e['round'], -e['_score'])):
            if len(picks) >= count:
                break
            copy = _copy_of(e, picks, index, groups)
            if copy:
                copies[e['path']] = copy
            else:
                picks.append(e)
    for e in graded:
        if e['path'] in copies:
            e['problems'].append(f'a copy or near-copy of {copies[e["path"]]}')
    rejected = [e for e in graded if e['problems']]
    for e in picks + rejected:
        e.pop('_score', None), e.pop('_i', None), e.pop('_heard', None)
    verdict = _verdict(picks, count, want, label)
    return {'brief': brief, 'category': label or None, 'measured_words': filters, 'need': need,
            'picks': picks, 'rejected': rejected[:10], 'rejected_total': len(rejected), 'rounds': rounds,
            **verdict, 'next_steps': next_steps(picks, rejected, count, need)}


def next_steps(picks, rejected, count, need):
    """What an agent can make when the library falls short: a loop from the right sound that only failed the
    loop check, or variations of a good one-shot when too few takes passed."""
    steps = []
    if need.get('loop') and len(picks) < count:
        only_loop = [e for e in rejected if e['problems'] == ['not measured as loopable']
                     and e['confidence'] != 'low' and e['seconds'] >= 2]
        for e in only_loop[:count - len(picks)]:
            steps.append({'tool': 'make_loop', 'file': e['path'],
                          'why': f'right sound ({e["confidence"]} confidence) that does not loop yet'})
    elif picks and len(picks) < count and not need.get('loop'):
        best = picks[0]
        if best['confidence'] != 'low' and best['seconds'] <= 5:
            steps.append({'tool': 'make_variations', 'file': best['path'], 'count': count - len(picks),
                          'why': f'only {len(picks)} of {count} takes passed; variations of the best fill the rest'})
    return steps


def pick_list(root, items, index=None):
    """Checked picks for every line of a cue list or scene breakdown, never using one file twice.

    items: [{'brief', 'count', 'min_seconds', 'max_seconds', 'loop', 'avoid'}] (only 'brief' is needed)."""
    from audio_search import Index
    index = index or Index(Path(root))
    used, out = [], []
    for item in items:
        if isinstance(item, str):
            item = {'brief': item}
        brief = str(item.get('brief') or '').strip()
        if not brief:
            continue
        result = pick(root, brief, int(item.get('count') or 1), item.get('min_seconds'), item.get('max_seconds'),
                      bool(item.get('loop')), item.get('avoid') or [], used, index=index)
        used += [p['path'] for p in result['picks']]
        out.append(result)
    ready = sum(r['ready'] for r in out)
    return {'items': out, 'ready': ready == len(out) and bool(out),
            'verdict': f'{ready} of {len(out)} cues ready with checked picks.' +
                       ('' if ready == len(out) else ' Not ready: ' + '; '.join(
                           f"{r['brief']} ({r['verdict']})" for r in out if not r['ready']))}


def parse_cue(line):
    """'rain loop | count=3 loop min=5 max=60 avoid=thunder' -> pick_list item."""
    brief, _, options = line.partition('|')
    item = {'brief': brief.strip()}
    for word in options.split():
        key, _, value = word.partition('=')
        if key == 'loop':
            item['loop'] = True
        elif key == 'count' and value.isdigit():
            item['count'] = int(value)
        elif key in ('min', 'max'):
            item[f'{key}_seconds'] = float(value)
        elif key == 'avoid' and value:
            item.setdefault('avoid', []).append(value)
    return item


def rejected_by_user(folder):
    """Sounds a person rejected in the browser (AUDIO_VERDICTS.json): never picked again."""
    try:
        verdicts = json.loads((Path(folder) / 'AUDIO_VERDICTS.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return set()
    return {p for p, v in verdicts.items() if isinstance(v, dict) and v.get('verdict') == 'reject'}


def _copy_of(entry, picks, index, groups):
    for other in picks:
        if groups.get(entry['path']) and groups.get(entry['path']) == groups.get(other['path']):
            return other['path']
        a, b = index.audio[entry['_i']], index.audio[other['_i']]
        if np.any(a) and np.any(b) and float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)) >= NEAR_COPY:
            return other['path']
    return None


def _verdict(picks, count, want, label):
    """One plain sentence for the agent to pass on, and whether a person's ear would still help."""
    if not picks:
        return {'verdict': 'Nothing in the library passes the checks for this brief. Loosen a limit, search other '
                           'words, or generate the sound.', 'ready': False}
    levels = [p['confidence'] for p in picks]
    short = f'{len(picks)} of {count} asked' if len(picks) < count else f'{len(picks)}'
    if all(level == 'high' for level in levels):
        text = f'{short} checked pick{"s" if len(picks) > 1 else ""}, all high confidence.'
    else:
        text = (f'{short} checked pick{"s" if len(picks) > 1 else ""}: ' +
                ', '.join(f'{levels.count(k)} {k}' for k in ('high', 'medium', 'low') if levels.count(k)) +
                ' confidence.')
    if not want:
        text += ' The brief names no sound category, so the check rests on the audio and the measured words.'
    elif label:
        text += f' Asked category: {label}.'
    if len(picks) < count:
        text += ' No other candidate passed every check.'
    return {'verdict': text, 'ready': len(picks) >= count and 'low' not in levels}


def check():
    """Grading on hand-made candidates; needs no model or library."""
    taxonomy = ucs.load_taxonomy()
    byid = {r['catid']: r for r in taxonomy}
    want, families, label = wanted('wooden door slam', taxonomy)
    assert want and all(byid[c]['category'] == 'DOORS' for c in want), want
    door = sorted(want)[0]
    water = next(r['catid'] for r in taxonomy if r['category'] == 'WATER')

    def card(cid, confidence, also=()):
        rows = [byid[cid]] + [byid[a] for a in also]
        return {'confidence': confidence, 'summary': 'x', 'candidates': [
            {'catid': r['catid'], 'category': r['category'].title(), 'subcategory': r['subcategory'].title()}
            for r in rows]}

    base = {'path': 'Pack/a.wav', 'recognition_status': 'recognised', 'seconds': 0.8, 'loudest': -20.0, 'peak': -3.0,
            'words': ['short'], 'failed_words': [], 'audio_rank': 3}
    g = grade({**base, 'card': card(door, 'sure')}, want, families, byid, {})
    assert g['passed'] and g['confidence'] == 'high', g
    g = grade({**base, 'card': card(water, 'sure')}, want, families, byid, {})
    assert not g['passed'] and 'not the category asked for' in g['problems'][0], g
    g = grade({**base, 'card': card(water, 'a guess', [door])}, want, families, byid, {})
    assert g['passed'] and g['confidence'] == 'medium', g
    g = grade({**base, 'audio_rank': 900, 'card': card(water, 'a guess')}, want, families, byid, {})
    assert g['passed'] and g['confidence'] == 'low', g
    g = grade({**base, 'card': card(door, 'sure')}, want, families, byid, {'max_seconds': 0.5, 'loop': True})
    assert len(g['problems']) == 2 and not g['passed'], g
    g = grade({**base, 'peak': 0.4, 'loudest': -70.0, 'failed_words': ['bright'], 'card': card(door, 'sure')},
              want, families, byid, {})
    assert len(g['problems']) == 3, g
    g = grade({**base, 'path': 'Pack/cartoon_door.wav', 'card': card(door, 'sure')}, want, families, byid,
              {'avoid': ['cartoon']})
    assert g['problems'] == ['mentions "cartoon", which the brief avoids'], g
    g = grade({**base, 'recognition_status': 'digital silence', 'card': {}}, want, families, byid, {})
    assert not g['passed'], g
    layered = {'parts': [('wooden door slam', {'DOORS'}), ('rain', {'WATER'})]}
    g = grade({**base, 'card': card(door, 'sure')}, want, families, byid, layered)  # soft: a quiet layer unheard
    assert g['passed'] and g['confidence'] == 'low' and g['parts_heard'] == 1, g
    assert any('"rain" was not clearly heard' in r for r in g['reasons']), g
    g = grade({**base, 'card': card(water, 'sure')}, want, families, byid,  # nothing it names heard: rejected
              {'parts': [('wooden door slam', {'DOORS'}), ('dog bark', {'ANIMALS'})]})
    assert not g['passed'] and len([p for p in g['problems'] if 'was not heard' in p]) == 2, g
    global LAYER_MODE
    LAYER_MODE = 'strict'
    try:
        g = grade({**base, 'card': card(door, 'sure')}, want, families, byid, layered)
        assert not g['passed'] and g['problems'] == ['"rain" was not heard in it'], g
    finally:
        LAYER_MODE = 'soft'
    g = grade({**base, 'card': {**card(door, 'sure'), 'layers': [{'catid': water}]}}, want, families, byid, layered)
    assert g['passed'] and not g['problems'], g
    assert parse_cue('rain loop | count=3 loop min=5 avoid=thunder') == {
        'brief': 'rain loop', 'count': 3, 'loop': True, 'min_seconds': 5.0, 'avoid': ['thunder']}
    assert parse_cue('door slam') == {'brief': 'door slam'}
    v = _verdict([{'confidence': 'high'}], 2, want, label)
    assert not v['ready'] and 'No other candidate' in v['verdict'], v
    assert _verdict([], 1, want, label)['ready'] is False
    assert _verdict([{'confidence': 'high'}], 1, set(), '')['ready'] is True
    steps = next_steps([], [{'path': 'Rain/r.wav', 'problems': ['not measured as loopable'], 'confidence': 'high',
                              'seconds': 30.0}], 1, {'loop': True})
    assert steps == [{'tool': 'make_loop', 'file': 'Rain/r.wav',
                      'why': 'right sound (high confidence) that does not loop yet'}], steps
    steps = next_steps([{'path': 'F/step.wav', 'confidence': 'high', 'seconds': 0.4}], [], 5, {})
    assert steps[0]['tool'] == 'make_variations' and steps[0]['count'] == 4, steps
    assert next_steps([{'path': 'a', 'confidence': 'low', 'seconds': 0.4}], [], 3, {}) == []
    print('audio_pick check: PASS')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog='Example: python scripts/audio_pick.py --root D:/lib "rain loop" --count 3 --loop',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('brief', nargs='?', help='what the sound is for, in plain words; "check" runs the self-test')
    parser.add_argument('--list', type=Path, help='a cue list: one brief per line, options after "|" '
                                                  '(count=3 loop min=5 max=60 avoid=word); no file is used twice')
    parser.add_argument('--root', type=Path, help='a tagged library')
    parser.add_argument('--count', type=int, default=1, help='how many different sounds to pick (default 1)')
    parser.add_argument('--min-seconds', type=float, help='shortest acceptable length')
    parser.add_argument('--max-seconds', type=float, help='longest acceptable length')
    parser.add_argument('--loop', action='store_true', help='only sounds measured as loopable')
    parser.add_argument('--avoid', action='append', default=[], help='a word the pick must not mention (repeatable)')
    parser.add_argument('--json', action='store_true', help='print every check as JSON')
    a = parser.parse_args()
    if a.brief == 'check':
        return check()
    if not a.root:
        parser.error('give --root')
    if a.list:
        items = [parse_cue(line) for line in a.list.read_text(encoding='utf-8').splitlines()
                 if line.strip() and not line.lstrip().startswith('#')]
        import search_service
        result = search_service.ask({'command': 'pick_list', 'root': str(a.root.resolve()), 'items': items})
        if result is None:
            result = pick_list(a.root, items)
        if a.json:
            return print(json.dumps(result, indent=1))
        print(result['verdict'])
        for r in result['items']:
            print(f"\n{r['brief']}: {r['verdict']}")
            for p in r['picks']:
                print(f"  {p['path']}  [{p['confidence']}]")
        return
    if not a.brief:
        parser.error('give a brief or --list')
    request = {'command': 'pick', 'root': str(a.root.resolve()), 'brief': a.brief, 'count': a.count,
               'min_seconds': a.min_seconds, 'max_seconds': a.max_seconds, 'loop': a.loop, 'avoid': a.avoid}
    import search_service
    result = search_service.ask(request)
    if result is None:
        result = pick(a.root, a.brief, a.count, a.min_seconds, a.max_seconds, a.loop, a.avoid)
    if a.json:
        return print(json.dumps(result, indent=1))
    print(result['verdict'])
    for p in result['picks']:
        print(f"\n{p['path']}  [{p['confidence']}]\n  " + '; '.join(p['reasons'] or ['no supporting reading']))
    if result['rejected_total']:
        print(f"\n{result['rejected_total']} candidates dropped, for example:")
        for r in result['rejected'][:3]:
            print(f"  {r['path']}: {'; '.join(r['problems'])}")
    for step in result.get('next_steps', []):
        verb = 'make a loop from' if step['tool'] == 'make_loop' else f"make {step.get('count')} variations of"
        print(f"\nNext: {verb} {step['file']} (audio_make.py): {step['why']}")


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:  # a missing model is a setup problem: say how to fix it, without a traceback
        if type(exc).__name__ != 'ModelsMissing':
            raise
        print(exc, file=sys.stderr)
        sys.exit(2)
