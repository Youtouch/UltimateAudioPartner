"""Search a tagged library by description, cross-referencing three independent sources.

    python audio_search.py names --root D:/MySounds          # build name vectors (seconds; rerun after tagging)
    python audio_search.py find --root D:/MySounds "a wooden click sound effect" [--top 20]
    python audio_search.py check

Sources, each ranked on its own, then merged by reciprocal rank fusion (no score calibration needed):
  audio - CLAP: the query against each file's audio fingerprint (AUDIO_TAGS_clap.f32)
  name  - the cleaned file and folder name, by meaning (CLAP text side) plus exact words
  label - the query mapped to AudioSet labels, scored by the file's AudioSet label scores. Labels only CONFIRM
          files the other two found: on designed effects (clicks, UI) the tagger is often wrong.
A file found by several sources outranks one found by a single source. Each result keeps every
source's own score and rank: the evidence stays separate (parent and child labels are one source).

Plain words ("short punchy bright click") are FILTERS on measured values when the library has
AUDIO_DESCRIPTORS.csv (audio_describe.py): the sound word ranks, and files whose measures pass every plain word
(audio_describe.WORDS) come first, marked matches_words; the rest follow, so a word meant differently from its
measured definition cannot empty a search. A file without measurements never passes a filter.
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from library_metadata import metadata_directory, read_metadata, relative_path
import audio_describe

DIM = 512
RRF_K = 60
POOL = 500  # each source contributes its best POOL files to the fusion
PAIR = re.compile(r'(.+?) (\d+(?:\.\d+)?)(?:; |, |$)')
ABBR = {'amb': 'ambience', 'sfx': 'sound effect', 'fx': 'effect', 'clk': 'click', 'vox': 'voice', 'bg': 'background',
        'btn': 'button', 'imp': 'impact', 'wsh': 'whoosh', 'ftsp': 'footstep', 'trop': 'tropical', 'rurl': 'rural',
        'subn': 'suburb', 'mech': 'mechanical', 'elec': 'electric', 'notif': 'notification', 'gui': 'ui', 'perc': 'percussion'}
# Words that describe the catalogue, not the sound.
STOP = {'effect', 'effects', 'sound', 'sounds', 'pack', 'vol', 'volume', 'collection', 'bundle', 'audio', 'hero', 'audiohero',
        'alternates', 'alternate', 'for', 'of', 'the', 'and', 'new', 'mix', 'master', 'track', 'full', 'source', 'wav', 'mp3',
        'ogg', 'main', 'cut', 'intensity', 'copy', 'final', 'version', 'ver', 'alt', 'var', 'take', 'mono', 'stereo', 'loop',
        'loops', 'looped', 'softwarebundle', 'ultimatesfxforgames', 'misc', 'sfxs'}
CODE = re.compile(r'^(?:[a-z]{0,6}\d[a-z\d]*|\d+|[a-z])$')  # SDT2016605, dlbatm002, 03, single letters
SILENT_LABELS = {'Silence'}


def words(text):
    text = re.sub(r'\((?:RT )?[\d. #]+\)|\[.*?\]', ' ', text)
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', text)
    out = []
    for w in re.split(r'[^A-Za-z0-9]+', text.lower()):
        w = ABBR.get(w, w)
        if w and not CODE.match(w) and w not in STOP and w not in out:
            out.append(w)
    return out


def clean_name(rel, pack=''):
    """'FL_GFX_UI_Click_30.wav' under its pack -> 'ui clicks click'. Pack words are dropped: every file in it has them."""
    parts = relative_path(rel).split('/')
    if len(parts) == 1:
        parts.insert(0, '__catalogue__')
    pack_words = set(words(pack)) | set(words(parts[0]))
    folders = [p for p in parts[1:-1] if p.lower() != pack.lower()][-2:]
    return ' '.join(w for w in words(' '.join(folders + [parts[-1].rsplit('.', 1)[0]])) if w not in pack_words)


def drop_pack_constants(names, packs, share=0.6, minimum=10):
    """Remove words found in most files of a pack ('fl gfx', a vendor prefix): they cannot tell its sounds apart."""
    from collections import Counter, defaultdict
    members = defaultdict(list)
    for i, pack in enumerate(packs):
        members[pack].append(i)
    out = list(names)
    for idx in members.values():
        if len(idx) < minimum:
            continue
        counts = Counter(w for i in idx for w in set(names[i].split()))
        common = {w for w, c in counts.items() if c >= share * len(idx)}
        for i in idx:
            kept = [w for w in names[i].split() if w not in common]
            out[i] = ' '.join(kept) if kept else names[i]
    return out


PREPOSITIONS = {'at', 'in', 'on', 'with', 'without', 'of', 'under', 'over', 'for', 'from', 'by', 'near', 'during', 'like', 'into', 'through'}


def head(query):
    """The sound word of a description: the last word before any preposition.
    'a single soft wooden click' -> 'click'; 'birds at dawn' -> 'birds'; 'calm piano without voices' -> 'piano'."""
    kept = []
    for w in re.findall(r"[a-z]+", query.lower()):
        if w in PREPOSITIONS and kept:
            break
        kept.append(w)
    content = [w for w in kept if w not in STOP and w not in {'a', 'an', 'some', 'very'}]
    return ABBR.get(content[-1], content[-1]) if content else query.strip().lower()


# Words that join the sounds of a layered description: "thunder under rain, with a dog barking".
JOINERS = re.compile(r'\s*(?:[,;]|\bwith\b|\band\b|\bover\b|\bunder\b|\bwhile\b|\bthen\b|\bfollowed by\b|\bplus\b'
                     r'|\balong with\b|\bbehind\b|\bon top of\b|\bmixed with\b|\bas well as\b|\bbeneath\b)\s*', re.I)
# Words about when or where a part plays, not what it is.
FILLER = re.compile(r'\b(?:in the background|in the foreground|behind it|behind them|throughout|later|afterwards|after that'
                    r'|at the same time|the whole time|all along|at first|now and then|from time to time)\b', re.I)


def sound_parts(text, taxonomy=None):
    """A layered description's separate sounds, or [] when it names one sound.
    'steady rain on a roof, with a dog barking' -> ['steady rain on a roof', 'a dog barking'];
    'door opening and closing' -> [] (both halves are door sounds). A part counts when it names a sound
    category of its own; words that name none ("twice", "loudly") stay with the part before them."""
    pieces = [FILLER.sub(' ', p) for p in JOINERS.split(text)]
    pieces = [' '.join(p.split()) for p in pieces if p and re.search(r'[A-Za-z]{3}', p)]
    if len(pieces) < 2:
        return []
    tagging = str(Path(__file__).resolve().parent.parent / 'tagging')
    if tagging not in sys.path:
        sys.path.insert(0, tagging)
    import ucs
    taxonomy = taxonomy or ucs.load_taxonomy()
    byid = {r['catid']: r['category'] for r in taxonomy}
    parts, families = [], []
    for piece in pieces:
        fam = {byid[c] for c in ucs.resolve_query(piece, taxonomy, loose=True)['catids']}
        core = fam - {'AMBIENCE'}
        lone_action = len(piece.split()) == 1 and piece.lower().endswith(('ing', 'ed'))  # "opening and closing"
        if fam and parts and not lone_action and not any(core & (f - {'AMBIENCE'}) for f in families):
            parts.append(piece)
            families.append(fam)
        elif parts:
            parts[-1] += ' ' + piece
            families[-1] |= fam if not families[-1] else set()
        else:
            parts.append(piece)
            families.append(fam)
    real = [p for p, f in zip(parts, families) if f]
    return parts if len(real) >= 2 else []


def label_matches(word_stem, label_names):
    """AudioSet labels naming the sound word as a whole word: 'rain' -> Rain, Raindrop, never Train."""
    if not word_stem:
        return []
    pattern = re.compile(r'\b' + re.escape(word_stem))
    return [n for n in label_names if pattern.search(n.lower())]


def stem(w):
    for suffix in ('ing', 'es', 's', 'ed'):
        if len(w) > len(suffix) + 2 and w.endswith(suffix):
            return w[:-len(suffix)]
    return w


class Index:
    """The library's rows, their audio vectors, name vectors and label scores, loaded once."""

    def __init__(self, root, metadata_root=None):
        self.root = Path(root)
        self.metadata_root=metadata_directory(root,metadata_root)
        tags = {}
        import io
        tagfile=self.metadata_root/'AUDIO_TAGS.csv'
        with (tagfile.open(encoding='utf-8',newline='') if tagfile.exists() else io.StringIO('relative_path\n')) as f:
            for r in csv.DictReader(f):
                tags[relative_path(r['relative_path'])] = r  # last row wins
        metadata = read_metadata(self.root, tags, metadata_root=self.metadata_root)
        packs = {path: row.get('pack', '') for path, row in metadata.items()}
        seconds = {path: float(row.get('duration_seconds') or 0) for path, row in metadata.items()}
        audio = np.fromfile(self.metadata_root / 'AUDIO_TAGS_clap.f32', '<f4') if (self.metadata_root/'AUDIO_TAGS_clap.f32').exists() else np.zeros(0,'<f4')
        audio = audio[:len(audio) // DIM * DIM].reshape(-1, DIM)
        self.paths, self.names, rows = [], [], []
        self.status=[]
        for rel, meta in metadata.items():
            r=tags.get(rel,{})
            try:row=int(r.get('clap_row') or -1)
            except (ValueError,TypeError):row=-1
            self.paths.append(rel);self.names.append(clean_name(rel,packs.get(rel,'')))
            rows.append(row if 0<=row<len(audio) else -1)
            self.status.append(meta.get('recognition_status') or r.get('recognition_status') or ('recognised' if row>=0 else 'not tagged'))
        self.names = drop_pack_constants(self.names, [packs.get(p) or p.split('/')[0] for p in self.paths])
        self.audio = np.stack([audio[row] if row>=0 else np.zeros(DIM,'<f4') for row in rows]) if rows else np.zeros((0,DIM),'<f4')
        self.rows = np.array(rows)  # each file's row in AUDIO_TAGS_clap.f32
        self.labels = [dict((k, float(v)) for k, v in PAIR.findall(tags.get(p,{}).get('top_labels',''))) for p in self.paths]
        self.silence = np.array([float(tags.get(p,{}).get('silence') or 0) for p in self.paths])
        self.label_text = [tags.get(p,{}).get('top_labels','') + ' ' + tags.get(p,{}).get('timeline', '') for p in self.paths]
        self.seconds = np.array([seconds.get(p, 0.0) for p in self.paths])
        descriptors = audio_describe.read_descriptors(self.root)
        self.table = audio_describe.table_for(self.paths, descriptors) if descriptors else None
        self.name_vectors = self._name_vectors()

    def parse(self, query):
        """(sound text, plain-word filters). Without measurements every word stays in the text, as before."""
        return audio_describe.split_query(query) if self.table is not None else (query, [])

    def word_keep(self, filters):
        keep = np.ones(len(self.paths), bool)
        for word in filters:
            keep &= audio_describe.word_mask(word, self.table)
        return keep

    def words(self, i):
        return audio_describe.words_for(self.table, i) if self.table is not None else []

    def _name_vectors(self):
        """Cached per name text, so a growing library only embeds new names."""
        from demo_metadata import read_demo
        if read_demo(self.root):
            return np.zeros((len(self.names), DIM), '<f4')
        cache = self.metadata_root / 'AUDIO_NAMES_clap.npz'
        known = {}
        if cache.exists():
            data = np.load(cache, allow_pickle=False)
            known = dict(zip(data['names'].tolist(), data['vectors']))
        if not np.any(self.rows>=0):return np.zeros((len(self.names),DIM),'<f4')
        missing = sorted({n for i,n in enumerate(self.names) if self.rows[i]>=0 and n not in known})
        if missing:
            from audio_tag import embed_text
            for i in range(0, len(missing), 256):
                for n, v in zip(missing[i:i + 256], embed_text([n or 'unnamed sound' for n in missing[i:i + 256]])):
                    known[n] = v
            names = sorted(known)
            try:np.savez(cache, names=np.array(names), vectors=np.stack([known[n] for n in names]).astype('<f4'))
            except PermissionError:pass  # In-memory name search remains usable on read-only libraries.
        return np.stack([known.get(n,np.zeros(DIM,'<f4')) for n in self.names]) if self.names else np.zeros((0, DIM), '<f4')

    def sources(self, query):
        """Each source's score for every file, kept apart, plus each source's weight for this query."""
        from demo_metadata import read_demo, name_sources
        if read_demo(self.root):
            return name_sources(self, query, words, stem)
        if not np.any(self.rows>=0):
            wanted={stem(w) for w in words(query)}
            score=np.array([float(len(wanted & {stem(w) for w in words(n)})) for n in self.names])
            return {'name':np.where(score>0,score,-np.inf)},{},{'name':1.}
        from audio_tag import embed_text, label_names as tagger_labels
        main = head(query)
        q = embed_text([query, f'the sound of {query}', main])
        q_audio = q[:2].mean(0) / np.linalg.norm(q[:2].mean(0))
        audio = np.where(self.rows>=0,self.audio @ q_audio,-np.inf)
        # name: the sound word counts most ("click" in "a single soft wooden click"); describing words refine.
        main_stem = stem(main)
        others = {stem(w) for w in words(query) if len(w) > 2} - {main_stem}
        name_stems = [{stem(w) for w in n.split()} for n in self.names]
        name = (0.5 * (self.name_vectors @ q[0]) + 0.5 * (self.name_vectors @ q[2])
                + np.array([0.3 * (main_stem in s) + 0.05 * len(others & s) for s in name_stems]))
        name=np.where((self.rows>=0)|(name>0),name,-np.inf)
        # label: AudioSet labels that name the sound word outright; failing that, the nearest by meaning, at half weight
        label_names = tagger_labels()
        direct = {n: 1.0 for n in label_matches(main_stem, label_names)}
        if direct:
            wanted, weight = direct, 1.0
        else:
            if getattr(self, '_label_vectors', None) is None:  # 527 fixed names: embed once, then from disk
                self._label_vectors = label_vectors(label_names)
            sims = self._label_vectors @ q[0]
            top = np.argsort(-sims)[:5]
            wanted, weight = {label_names[i]: float(sims[i]) for i in top if sims[i] >= sims[top[0]] - 0.08}, 0.5
        label = np.array([max([s * lab.get(n, 0.0) for n, s in wanted.items()] or [0.0]) for lab in self.labels])
        return {'audio': audio, 'name': name, 'label': label}, wanted, {'audio': 1.0, 'name': 1.0, 'label': weight}

    part_mode = 'label_sum'  # how parts of a layered description combine: 'label_min', 'label_sum', 'min', 'sum', 'off'
    part_k = RRF_K
    part_weight = 1.0

    def _parts(self, text):
        try:
            return sound_parts(text)
        except (ImportError, OSError, ValueError):  # no taxonomy: search the description as one sound, as before
            return []

    def find(self, query, top=50, keep=None):
        """Fused ranking. `keep` is an optional boolean mask from the caller's filters; plain words in the
        query add their own (see parse)."""
        text, filters = self.parse(query)
        match = self.word_keep(filters) if filters else None
        if not text.strip():  # only plain words: every file that passes, shortest first
            ok = match & (True if keep is None else keep)
            order = [i for i in np.argsort(self.seconds, kind='stable') if ok[i]][:top]
            return [{'path': self.paths[i], 'row': int(self.rows[i]), 'score': 0.0, 'name': self.names[i],
                     'words': self.words(i), 'matches_words': True, 'evidence': {}} for i in order], {}
        scores, wanted, weights = self.sources(text)
        parts = [(self.sources(p), p) for p in self._parts(text)]
        for (_, part_wanted, _), _ in parts:
            wanted = {**part_wanted, **wanted}

        def fuse_one(scores, wanted, weights, mask):
            fused, ranks = np.zeros(len(self.paths)), {}
            found = np.zeros(len(self.paths), bool)
            for source, s in scores.items():  # audio and name find; label only confirms what they found
                s = np.where(mask, s, -np.inf) if mask is not None else s
                if source == 'label':
                    s = np.where(found & (s > 0), s, -np.inf)
                order = np.argsort(-s)[:POOL]
                order = order[np.isfinite(s[order])]
                r = np.full(len(self.paths), -1)
                r[order] = np.arange(len(order))
                ranks[source] = r
                fused[order] += weights[source] / (RRF_K + np.arange(len(order)))
                found[order] = True
            # Mostly-silent files only surface when the query is about silence.
            if not SILENT_LABELS & set(wanted):
                fused[self.silence >= 0.5] *= 0.25
            return fused, ranks

        def fuse(mask):
            fused, ranks = fuse_one(scores, wanted, weights, mask)
            if parts and self.part_mode != 'off':
                # A layered description: each sound ranks the files on its own. 'min' credits a file by its worst
                # part, so only files that hold every sound gain; 'sum' credits each part separately.
                per = []
                for (part_scores, part_wanted, part_weights), _ in parts:
                    if self.part_mode.startswith('label') and 'label' in part_scores:
                        # What the tagger heard in each file: quieter layers show up in its labels even when the
                        # file's single audio fingerprint is dominated by the loudest sound.
                        part = np.where(mask, part_scores['label'], 0.0) if mask is not None else part_scores['label']
                    else:
                        part, _ = fuse_one(part_scores, part_wanted, part_weights, mask)
                    order = np.argsort(-part)
                    order = order[part[order] > 0]
                    r = np.zeros(len(self.paths))
                    r[order] = 1.0 / (self.part_k + np.arange(len(order)))
                    per.append(r)
                per = np.array(per)
                extra = per.min(axis=0) * len(per) if self.part_mode in ('min', 'label_min') else per.sum(axis=0)
                fused = fused + extra * self.part_weight
            return fused, ranks

        fused, ranks = fuse(keep)
        best = [i for i in np.argsort(-fused) if fused[i] > 0]
        if match is not None:
            # Files that pass the plain words come first, ranked among themselves; the rest follow, so a word whose
            # measured meaning differs from what the writer meant ("soft" timbre, not a slow attack) cannot empty a search.
            fused_m, ranks_m = fuse(match & (True if keep is None else keep))
            passing = [i for i in np.argsort(-fused_m) if fused_m[i] > 0]
            for source in ranks:
                ranks[source] = np.where(match, ranks_m[source], ranks[source])
            fused = np.where(match, fused_m, fused)
            best = passing + [i for i in best if not match[i]]
        return [{'path': self.paths[i], 'row': int(self.rows[i]), 'score': round(float(fused[i]) * 100, 3), 'name': self.names[i],
                 'recognition_status':getattr(self,'status',['recognised']*len(self.paths))[i], 'words': self.words(i), 'matches_words': None if match is None else bool(match[i]),
                 'evidence': {src: {'rank': int(ranks[src][i]) + 1 if ranks[src][i] >= 0 else None,
                                    'score': round(float(scores[src][i]), 3) if np.isfinite(scores[src][i]) else None} for src in scores}}
                for i in best[:top]], wanted


def label_vectors(names):
    """CLAP text vectors of 'the sound of <label>' for every tagger label, cached on disk (see text_vectors)."""
    return text_vectors([f'the sound of {n.lower()}' for n in names])


def text_vectors(prompts):
    """CLAP text vectors of fixed prompts, cached per model and prompt list in the user's cache folder (UAP_CACHE),
    so only the first use on a machine embeds them."""
    import hashlib
    from audio_tag import CLAP, embed_text
    prompts = list(prompts)
    key = hashlib.sha256(json.dumps([CLAP, prompts]).encode('utf-8')).hexdigest()[:16]
    folder = Path(os.environ.get('UAP_CACHE') or Path.home() / '.cache' / 'ultimate-audio-partner')
    cache = folder / f'text_vectors_{key}.npy'
    try:
        vectors = np.load(cache, allow_pickle=False)
        if vectors.shape == (len(prompts), DIM) and np.isfinite(vectors).all():
            return vectors
    except (OSError, ValueError):
        pass
    vectors = np.concatenate([np.asarray(embed_text(prompts[i:i + 256]), dtype='<f4')
                              for i in range(0, len(prompts), 256)]) if prompts else np.zeros((0, DIM), '<f4')
    try:
        folder.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix('.tmp.npy')
        np.save(temporary, vectors)
        temporary.replace(cache)
    except OSError:
        pass
    return vectors


def category_search(root, query, precision=.9):
    """Return the entire uncalibrated source category set, or None for a descriptive ranked query.

    This path never creates a name cache or loads a text model. Plain measured words reorder
    the category set; they do not remove category members or change its calibration claim.
    """
    import sys
    tagging = str(Path(__file__).resolve().parent.parent / 'tagging')
    if tagging not in sys.path:
        sys.path.insert(0, tagging)
    import recall_tags
    import ucs
    resolved = ucs.resolve_query(query, aliases=ucs.read_aliases(root))
    if not resolved.get('catids'):
        return None
    data = recall_tags.query_catalog(root, query, precision=precision)
    if data is None or ('catalog' in data and data['catalog'] is None):
        return None
    data = dict(data)
    results = [dict(row) for row in data.get('results', [])]
    descriptors = audio_describe.read_descriptors(Path(root))
    remaining = resolved.get('remaining_query', '')
    sound, filters = audio_describe.split_query(remaining) if descriptors else (remaining, [])
    if descriptors and filters and results:
        table = audio_describe.table_for([r['path'] for r in results], descriptors)
        matches = np.ones(len(results), bool)
        for word in filters:
            matches &= audio_describe.word_mask(word, table)
        for i, row in enumerate(results):
            row['matches_words'] = bool(matches[i])
            row['words'] = audio_describe.words_for(table, i)
        results.sort(key=lambda r: not r['matches_words'])
    data.update(results=results, filters=filters, sound=resolved.get('label', query),
                matching=sum(bool(r.get('matches_words')) for r in results), mode='category')
    data.setdefault('coverage', {})['remaining_query'] = sound
    data['coverage']['measured_words'] = 'Matching measurements listed first; every category member remains included.'
    return data


def like_score(approved, rejected):
    """Mean similarity to the approved examples, less half of any lead the closest rejected one has over it."""
    return approved - 0.5 * np.maximum(0, rejected - approved)


def like(index, approved, rejected=(), avoid=None, min_seconds=0, top=20, exact=False):
    """Files that sound like the approved examples and unlike the rejected ones (path substrings), by audio vector.
    `avoid` drops any file whose path or labels (any analysed window) match the regex: a missing label is not an absence,
    so name the words too (Voice, Lyric, Vocal). Set exact=True for saved relative paths."""
    # Saved verdicts identify exact files; the CLI retains its convenient substring matching.
    def pick(examples):
        if exact:
            wanted = {relative_path(example) for example in examples}
            return [i for i, path in enumerate(index.paths) if path in wanted]
        return [i for i, path in enumerate(index.paths) if any(example.lower() in path.lower() for example in examples)]
    a, r = pick(approved), pick(rejected)
    if not a:
        raise SystemExit('no library file matches the approved examples: ' + ', '.join(approved))
    return rank_like(index, index.audio[a], index.audio[r] if r else None, set(a) | set(r), avoid, min_seconds, top)


def rank_like(index, approved, rejected=None, skip=(), avoid=None, min_seconds=0, top=20):
    """Library files ranked by closeness to the approved vectors, away from the rejected ones."""
    sim_a = index.audio @ np.asarray(approved).T
    score = like_score(sim_a.mean(axis=1), (index.audio @ np.asarray(rejected).T).max(axis=1)
                       if rejected is not None and len(rejected) else np.zeros(len(index.paths)))
    pattern = re.compile(avoid, re.I) if avoid else None
    out, seen = [], set()
    for i in np.argsort(-score):
        base = index.paths[i].rsplit('/', 1)[-1].rsplit('.', 1)[0].lower()  # a WAV and its MP3 copy are one result
        if i in skip or base in seen or index.seconds[i] < min_seconds:
            continue
        if pattern and (pattern.search(index.label_text[i]) or pattern.search(index.paths[i])):
            continue
        seen.add(base)
        row = {'path': index.paths[i], 'score': round(float(score[i]), 3), 'approved': round(float(sim_a[i].mean()), 3),
               'seconds': round(float(index.seconds[i]), 1), 'labels': index.label_text[i].split(' 0-')[0][:120]}
        if hasattr(index, 'words'):
            row['words'] = index.words(i)
        out.append(row)
        if len(out) == top:
            break
    return out


def file_vectors(files):
    """CLAP fingerprints of audio files outside the library (their first 10 s, as tagging does)."""
    from audio_tag import CLAP_WINDOW, decode, embed_audio
    clips = []
    for f in files:
        y48, _ = decode(Path(f), CLAP_WINDOW)
        clips.append(y48[:48000 * CLAP_WINDOW])
    return embed_audio(clips)


def like_files(index, files, rejected_files=(), avoid=None, min_seconds=0, top=20):
    """Library files that sound like reference clips from anywhere (a game capture, a sound found online...).
    Library files that are byte-for-byte the same clip rank first; that is expected."""
    files = [Path(f) for f in files]
    missing = [str(f) for f in list(files) + [Path(f) for f in rejected_files] if not f.is_file()]
    if missing:
        raise SystemExit('not a file: ' + ', '.join(missing))
    approved = file_vectors(files)
    rejected = file_vectors(rejected_files) if rejected_files else None
    return rank_like(index, approved, rejected, (), avoid, min_seconds, top)


def collapse_duplicates(results, groups, top):
    """Keep the best-ranked file of each duplicate set (AUDIO_GROUPS.csv), listing the copies it stands for."""
    out, kept = [], {}
    for r in results:
        dup = groups.get(r['path'], {}).get('duplicate_set')
        if dup and dup in kept:
            kept[dup].setdefault('also_in', []).append(r['path'])
            continue
        if dup:
            kept[dup] = r
        out.append(r)
    return out[:top]


def check():
    pack = [f'FL_GFX_{kind}_{n}.wav' for kind in ('UI_Click', 'Magic_Spell', 'Coin_Drop', 'Door_Slam') for n in range(3)]
    cleaned = drop_pack_constants([clean_name('Ultimate/' + f, 'Ultimate') for f in pack], ['Ultimate'] * len(pack))
    assert cleaned[0] == 'ui click' and cleaned[3] == 'magic spell', cleaned[:4]
    assert drop_pack_constants(['ui click'] * 3, ['small'] * 3) == ['ui click'] * 3  # a tiny pack keeps its words
    assert clean_name('AudioHero/africa/AMBTrop_JungleBird Chirp_MONKY005.wav', 'africa') == 'ambience tropical jungle bird chirp', \
        clean_name('AudioHero/africa/AMBTrop_JungleBird Chirp_MONKY005.wav', 'africa')
    assert 'rt' not in clean_name('Pack/Evening (RT 4.745)/Ambient Vol2 Evening Intensity 1.wav', 'Pack').split()
    assert stem('clicks') == 'click' and stem('chirping') == 'chirp'
    assert label_matches('rain', ['Train', 'Rain', 'Raindrop', 'Rain on surface']) == ['Rain', 'Raindrop', 'Rain on surface']
    assert label_matches('click', ['Clicking', 'Tick', 'Clickety-clack']) == ['Clicking', 'Clickety-clack']
    assert head('a single soft wooden click') == 'click' and head('birds at dawn') == 'birds'
    assert head('calm piano without voices') == 'piano' and head('a short UI confirmation') == 'confirmation'
    # Layered descriptions split into their sounds; one sound with an action stays whole.
    assert sound_parts('distant thunder under steady rain on a tin roof, with a dog barking twice') == \
        ['distant thunder', 'steady rain on a tin roof', 'a dog barking twice']
    assert sound_parts('An engine idling in the background, and footsteps walking') == ['An engine idling', 'footsteps walking']
    for one in ('door opening and closing', 'a single soft wooden click', 'birds at dawn', 'glass breaking with debris'):
        assert sound_parts(one) == [], (one, sound_parts(one))
    # Fusion: a file ranked 2nd by two sources beats one ranked 1st by a single source.
    two = 2 / (RRF_K + 1)
    one = 1 / (RRF_K + 0)
    assert two > one
    rows = [{'path': p} for p in ('a.wav', 'a.mp3', 'b.wav', 'c.wav')]
    one_set = {'a.wav': {'duplicate_set': 'd1'}, 'a.mp3': {'duplicate_set': 'd1'}}
    got = collapse_duplicates(rows, one_set, 3)
    assert [r['path'] for r in got] == ['a.wav', 'b.wav', 'c.wav'] and got[0]['also_in'] == ['a.mp3'], got
    # like: closer to the approved wins; a file nearer a rejected example than the approved loses half that lead.
    assert like_score(.7, .5) == .7 and abs(like_score(.6, .9) - .45) < 1e-9 and like_score(.6, .9) < like_score(.5, .4)
    filter_check()
    print('PASS audio_search check: names cleaned, stems, fusion favours agreement, plain words filter on measures')


def filter_check(trials=20):
    """A real synthetic library, measured by audio_describe: a long dark sound NAMED click and a short bright
    click with an uninformative name. Fused search alone prefers the named one (as name and audio sources do on
    such a pair); 'short bright click' must put the short bright click first in every trial."""
    import tempfile
    from unittest.mock import patch
    import soundfile as sf
    from scipy.signal import butter, sosfilt
    sr, rng = 48000, np.random.default_rng(3)
    t = np.arange(int(1.5 * sr)) / sr
    sounds = {'Pack/click_heavy.wav': sosfilt(butter(4, 300, 'lowpass', fs=sr, output='sos'), rng.standard_normal(len(t)))
              * np.exp(-t / 0.5) * 2,
              'Pack/sample_07.wav': np.concatenate([sosfilt(butter(4, 5000, 'highpass', fs=sr, output='sos'),
                                                            rng.standard_normal(int(0.03 * sr))) * np.hanning(int(0.03 * sr)),
                                                   np.zeros(int(0.05 * sr))])}
    fade = np.minimum(1, np.minimum(np.arange(sr), np.arange(sr)[::-1]) / (0.05 * sr))
    for k in range(6):  # one-second fillers across the spectrum, so 'bright' and 'dark' are percentiles of a real spread
        sounds[f'Pack/filler_{k}.wav'] = sosfilt(butter(2, [300 + 300 * k, 900 + 600 * k], 'bandpass', fs=sr, output='sos'),
                                                 rng.standard_normal(sr)) * fade
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for rel, y in sounds.items():
            (root / rel).parent.mkdir(exist_ok=True)
            sf.write(root / rel, (0.5 * y / np.abs(y).max()).astype('float32'), sr)
        audio_describe.library(root, workers=1)
        index = Index.__new__(Index)
        index.root, index.paths = root, sorted(sounds)
        index.names = [clean_name(p, 'Pack') for p in index.paths]
        index.rows, index.silence = np.arange(len(index.paths)), np.zeros(len(index.paths))
        index.seconds = np.array([1.0] * len(index.paths))
        index.table = audio_describe.table_for(index.paths, audio_describe.read_descriptors(root))
        heavy, bright = index.paths.index('Pack/click_heavy.wav'), index.paths.index('Pack/sample_07.wav')
        assert set(audio_describe.words_for(index.table, bright)) >= {'short', 'bright'}, audio_describe.words_for(index.table, bright)
        assert not {'short', 'bright'} & set(audio_describe.words_for(index.table, heavy))
        for trial in range(trials):
            noise = np.random.default_rng(trial).random((3, len(index.paths)))
            scores = {'audio': noise[0], 'name': noise[1], 'label': np.zeros(len(index.paths))}
            for s in ('audio', 'name'):
                scores[s][heavy] = 2.0  # the named click leads both sources
            with patch.object(Index, 'sources', lambda self, q: (scores, {}, {'audio': 1, 'name': 1, 'label': .5})):
                plain = index.find('click', top=8)[0]
                filtered = index.find('short bright click', top=8)[0]
            assert plain[0]['path'] == 'Pack/click_heavy.wav', 'control: unfiltered fusion prefers the named long one'
            assert filtered[0]['path'] == 'Pack/sample_07.wav' and filtered[0]['matches_words'], filtered
            order = [r['path'] for r in filtered]
            assert order.index('Pack/click_heavy.wav') > order.index('Pack/sample_07.wav'), 'the long dark one follows, unmatched'
            assert not next(r for r in filtered if r['path'] == 'Pack/click_heavy.wav')['matches_words']
        index.table = None  # without measurements the same words are ordinary query text again
        with patch.object(Index, 'sources', lambda self, q: (scores, {}, {'audio': 1, 'name': 1, 'label': .5})):
            assert index.find('short bright click', top=8)[0][0]['path'] == 'Pack/click_heavy.wav'


def main():
    parser = argparse.ArgumentParser(
        description='Search a tagged library by words or approved examples.',
        epilog='Example: python scripts/audio_search.py find --root MySounds "a wooden click"',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest='cmd', required=True, title='commands', help='available commands')
    n = sub.add_parser(
        'names',
        description='Cache cleaned file-name text vectors for a tagged library.',
        epilog='Example: python scripts/audio_search.py names --root MySounds',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        help='Cache cleaned file-name text vectors for a tagged library.',
    )
    n.add_argument('--root', type=Path, required=True, help='folder containing the audio library')
    f = sub.add_parser(
        'find',
        description='Rank audio, name and label evidence, then prefer measured word matches.',
        epilog='Example: python scripts/audio_search.py find --root MySounds "short bright click"',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        help='Rank audio, name and label evidence, then prefer measured word matches.',
    )
    f.add_argument('query', help='text description of the wanted sound')
    f.add_argument('--root', type=Path, required=True, help='folder containing the audio library')
    f.add_argument('--top', type=int, default=20, help='maximum ranked descriptive matches; category searches return all members')
    f.add_argument('--precision', type=float, default=.9, choices=(.8, .9), help='display target only; category candidates remain uncalibrated')
    k = sub.add_parser(
        'like',
        help='sounds like the approved examples, unlike the rejected ones',
        description='Rank from approved examples, with optional rejected counter-examples.',
        epilog='Example: python scripts/audio_search.py like --root MySounds --approved Click_01.wav --rejected Rattle_01.wav',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    k.add_argument('--root', type=Path, required=True, help='folder containing the audio library')
    k.add_argument('--approved', nargs='+', default=[], help='path substrings of approved library files')
    k.add_argument('--file', nargs='+', default=[], type=Path,
                   help='audio files from anywhere (outside the library) to sound like, e.g. a game capture')
    k.add_argument('--rejected', nargs='*', default=[], help='path substrings of rejected counter-examples')
    k.add_argument('--avoid', help='regex over file paths and labels in every window, e.g. "Choir|Sing|Speech|Organ|Voice|Lyric|Vocal"')
    k.add_argument('--min-seconds', type=float, default=0, help='minimum full-file duration in seconds')
    k.add_argument('--top', type=int, default=20, help='maximum number of results to return')
    sub.add_parser(
        'check',
        description='Run synthetic checks without a library or model download.',
        epilog='Example: python scripts/audio_search.py check',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        help='Run synthetic checks without a library or model download.',
    )
    a = parser.parse_args()
    if a.cmd == 'check':
        return check()
    if a.cmd in ('find', 'like'):
        import search_service
        request = {'command': a.cmd, 'root': str(a.root.resolve())}
        if a.cmd == 'find':
            request.update(query=a.query, top=a.top, precision=a.precision)
        else:
            if not a.approved and not a.file:
                raise SystemExit('give --approved library files or --file clips')
            request.update(approved=a.approved, rejected=a.rejected, avoid=a.avoid, min_seconds=a.min_seconds, top=a.top,
                           files=[str(f.resolve()) for f in a.file])
        answer = search_service.ask(request)
        if answer is not None:
            return print(json.dumps(answer, indent=1))
    if a.cmd == 'find':
        return print(json.dumps(find_json(a.root, a.query, a.top, a.precision), indent=1))
    index = Index(a.root)
    if a.cmd == 'names':
        return print(f'{len(index.names)} names embedded, cache at {a.root / "AUDIO_NAMES_clap.npz"}')
    if a.cmd == 'like':
        if a.file:
            return print(json.dumps(like_files(index, a.file, (), a.avoid, a.min_seconds, a.top), indent=1))
        if not a.approved:
            raise SystemExit('give --approved library files or --file clips')
        return print(json.dumps(like(index, a.approved, a.rejected, a.avoid, a.min_seconds, a.top), indent=1))


def find_json(root, query, top=20, precision=.9, index=None):
    """What `find` prints: the whole category set for a category word, else the fused ranking.
    `index` may be a callable returning an already loaded Index (the search service keeps one)."""
    root = Path(root)
    category = category_search(root, query, precision)
    if category is not None:
        return category
    index = index() if callable(index) else (index or Index(root))
    results, wanted = index.find(query, top * 2)  # room for the copies collapsed below
    groups = {}
    if (root / 'AUDIO_GROUPS.csv').exists():
        with (root / 'AUDIO_GROUPS.csv').open(encoding='utf-8', newline='') as f:
            groups = {r['relative_path']: r for r in csv.DictReader(f)}
    results = collapse_duplicates(results, groups, top)
    text, filters = index.parse(query)
    return {'sound': text, 'filters': filters, 'labels_used': wanted, 'results': results}


def demo_library(root):
    from demo_metadata import read_demo
    return bool(read_demo(Path(root)))


def warm_models():
    """Load what a word search needs, so the first real query does not pay for it."""
    from audio_tag import embed_text
    embed_text(['warm up'])


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:  # a missing model is a setup problem: say how to fix it, without a traceback
        if type(exc).__name__ != 'ModelsMissing':
            raise
        print(exc, file=sys.stderr)
        sys.exit(2)
