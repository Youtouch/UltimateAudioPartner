"""Other ways to word the CLAP prompts of each UCS subcategory, for the benches to compare on the same audio.

templates: the shipped prompts ("The sound of birds crow."), built from the category and subcategory names.
explained: two prompts built from the subcategory's own UCS explanation ("Birds in Corvid family, which
includes crows and ravens"), with cross-references and notes to editors cut off.
mixed: both together.
"""
import re

CUT = re.compile(r'\s*(?:,|;|\.|\()?\s*(?:see also|see |compare |not for |not to be |for modern|i\'d |probably|'
                 r'some overlap|this is |use this|aside from|usually |think |also see|bell-gong)', re.I)


def explained(row):
    text = (row.get('explanation') or '').strip()
    first = re.split(r'(?<=[a-z\)])\.\s', text + ' ', maxsplit=1)[0]
    first = CUT.split(first, maxsplit=1)[0].strip(' .,;:')
    first = first.split('...')[0]
    first = re.sub(r'\b(?:all )?(?:go|goes) here\b|\bhere$', '', first)
    first = re.sub(r'\b(?:base and )?general (\w+) category\b', r'general \1', first, flags=re.I)
    first = re.sub(r'\s+', ' ', first).strip(' .,;:')
    if re.search(r'not fitting another category', first, re.I):
        first = f"miscellaneous {row['category'].lower()} sounds"
    if len(first.split()) < 2:
        first = f"{row['category'].lower()} {row['subcategory'].lower()}, {first}".strip(' ,')
    first = first[0].lower() + first[1:] if first else first
    return [f'The sound of {first}.', f'A recording of {first}.']


def variants(taxonomy):
    out = {'templates': taxonomy}
    out['explained'] = [{**r, 'prompts': explained(r)} for r in taxonomy]
    out['mixed'] = [{**r, 'prompts': r['prompts'] + explained(r)} for r in taxonomy]
    return out


def score(rows, taxonomy, catids_means, want, keep=3):
    """{variant: {'audio_top1', 'top1', 'top3', 'family'}} for rows of (vector, tagger labels, class)."""
    import numpy as np
    import audio_identify as ai
    byid = {r['catid']: r for r in taxonomy}
    out = {}
    for name, (catids, means) in catids_means.items():
        a1 = t1 = t3 = fm = 0
        for vector, tagger, cls in rows:
            aud = ai.audio_reading(np.asarray(vector), catids, means)
            lab = ai.label_reading(tagger, taxonomy)
            c = [x['catid'] for x in ai.combine(aud, lab, set(), byid, ai.heard_families(tagger, taxonomy))]
            w = want(cls)
            fams = {byid[x]['category'] for x in w}
            a1 += bool(aud) and next(iter(aud)) in w
            t1 += bool(c) and c[0] in w
            t3 += bool(set(c[:keep]) & w)
            fm += bool(c) and byid[c[0]]['category'] in fams
        n = max(1, len(rows))
        out[name] = {'audio_top1': round(a1 / n, 3), 'top1': round(t1 / n, 3), 'top3': round(t3 / n, 3),
                     'family': round(fm / n, 3)}
    return out


if __name__ == '__main__':
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'skills/audio-designer/tagging'))
    import ucs
    for r in ucs.load_taxonomy()[::40]:
        print(r['catid'], explained(r))
