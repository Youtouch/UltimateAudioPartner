"""Let Claude and other AI agents search, identify and audition your sound library (MCP server over stdio).

    python scripts/mcp_server.py --root D:/MySounds          # what an MCP client runs
    claude mcp add ultimate-audio-partner -- python /path/to/skills/audio-designer/scripts/mcp_server.py --root D:/MySounds
    python scripts/mcp_server.py check                       # protocol and tool self-test on a synthetic library

Tools: library_status, pick_sounds, pick_sound_list, search_sounds, identify_sound, identify_library, describe_sound,
more_like_these, find_similar, listen_page, get_picks, export_sounds, make_loop, make_variations. Everything runs on this computer; nothing is uploaded. The protocol is JSON-RPC 2.0, one message
per line on stdin/stdout (the Model Context Protocol's stdio transport), with no extra dependency. Library code
that prints is redirected to stderr so it can never corrupt the protocol stream.
"""

import argparse
import contextlib
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'tagging')]

NAME = 'ultimate-audio-partner'
VERSION = '1.2.0'
PROTOCOLS = ('2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05')
INSTRUCTIONS = (
    'Sound library tools that let an agent choose sounds on its own; nobody has to listen. Start with '
    'library_status. For a scene or cue list, break it into one brief per sound and call pick_sound_list. '
    'To choose sounds for one need, call pick_sounds with a plain brief ("short wooden door slam") and '
    'any limits: it re-identifies and measures every candidate, drops the ones that fail, and returns checked picks '
    'with a confidence and reasons. Deliver high and medium picks directly (export_sounds). For a low pick, try other '
    'words or limits before delivering it, and say it is unverified. When exporting, give each need its own event '
    '(event="door_open") so its picks become variations of one game sound; for a Godot project add engine="godot". '
    'When the library has a bed but no loop, make_loop makes one; when a one-shot needs more variations than the '
    'library has, make_variations makes them. pick_sounds lists these as next_steps when they apply. Both check '
    'their results; deliver only ok ones. '
    'Report confidence honestly ("a guess" is a guess). '
    'Run identify_library once after tagging so category searches also find badly named files. listen_page and '
    'get_picks are optional polish for a user who wants to choose by ear; never require them. Never propose a sound '
    'the user rejected. Labels are a model\'s reading; measured words are exact.')


def _library(args, default):
    root = args.get('library') or default
    if not root:
        raise ValueError('No library: pass "library" (the folder of sounds) or start the server with --root')
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f'Library folder does not exist: {root}')
    return root


def _int(value, default, low, high):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


TOOLS = [
    {'name': 'library_status',
     'description': 'Check a sound library: how many files, whether they are tagged and measured, how many the user '
                    'liked or rejected, and what to run if something is missing. Call this first.',
     'inputSchema': {'type': 'object', 'properties': {
         'library': {'type': 'string', 'description': 'Folder of sounds (optional when the server has a default)'}}},
     'annotations': {'readOnlyHint': True}},
    {'name': 'pick_sounds',
     'description': 'Choose sounds for a brief with no listening step: searches, re-identifies each candidate, checks '
                    'it against the brief (category, the sound itself, measured words such as short or loopable, '
                    'length, loop, clipping, silence, words to avoid, no near-copies), retries with the category\'s '
                    'own descriptions when too few pass, and returns checked picks with a confidence (high, medium, '
                    'low), the reasons, and the rejected candidates with why. "ready" is true when every asked pick '
                    'passed with at least medium confidence.',
     'inputSchema': {'type': 'object', 'required': ['brief'], 'properties': {
         'brief': {'type': 'string', 'description': 'What the sound is for, sound first: "rain on a tin roof, loopable"'},
         'count': {'type': 'integer', 'description': 'How many different sounds (default 1, max 20)'},
         'min_seconds': {'type': 'number', 'description': 'Shortest acceptable length'},
         'max_seconds': {'type': 'number', 'description': 'Longest acceptable length'},
         'loop': {'type': 'boolean', 'description': 'Only sounds measured as loopable'},
         'avoid': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Words a pick must not mention'},
         'exclude': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Library paths not to pick again'},
         'library': {'type': 'string', 'description': 'Folder of sounds (optional when the server has a default)'}}},
     'annotations': {'readOnlyHint': True}},
    {'name': 'pick_sound_list',
     'description': 'Checked picks for a whole scene or cue list in one call. Break the scene into one brief per '
                    'sound first ("tavern crowd ambience" with loop, "wooden door open", "punch impact" with count 3). '
                    'Each cue is checked like pick_sounds, and no file is used for two cues. "ready" is true when '
                    'every cue is ready.',
     'inputSchema': {'type': 'object', 'required': ['cues'], 'properties': {
         'cues': {'type': 'array', 'description': 'One object per sound (max 50)', 'items': {
             'type': 'object', 'required': ['brief'], 'properties': {
                 'brief': {'type': 'string'}, 'count': {'type': 'integer'}, 'min_seconds': {'type': 'number'},
                 'max_seconds': {'type': 'number'}, 'loop': {'type': 'boolean'},
                 'avoid': {'type': 'array', 'items': {'type': 'string'}}}}},
         'library': {'type': 'string', 'description': 'Folder of sounds (optional when the server has a default)'}}},
     'annotations': {'readOnlyHint': True}},
    {'name': 'search_sounds',
     'description': 'Find sounds by description, e.g. "short wooden door slam" or "rain on a tin roof, loopable". '
                    'Put the sound first and describing words after. A UCS category word ("footsteps", "UI click") '
                    'returns the whole category. Results carry measured words (short, bright, loopable...), the '
                    'tagger\'s labels and the user\'s verdict.',
     'inputSchema': {'type': 'object', 'required': ['query'], 'properties': {
         'query': {'type': 'string', 'description': 'What the sound should be'},
         'top': {'type': 'integer', 'description': 'How many results (default 10, max 100)'},
         'library': {'type': 'string', 'description': 'Folder of sounds (optional when the server has a default)'}}},
     'annotations': {'readOnlyHint': True}},
    {'name': 'identify_sound',
     'description': 'Say in one sentence what a sound probably is: its likely UCS category, what the tagger heard, '
                    'measured words and length, with a confidence of "sure", "likely" or "a guess". Give library '
                    'paths (or a unique part of one) with a library, or full paths of loose files.',
     'inputSchema': {'type': 'object', 'required': ['paths'], 'properties': {
         'paths': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Files to identify (max 50)'},
         'library': {'type': 'string', 'description': 'Folder of sounds, for library paths'}}},
     'annotations': {'readOnlyHint': True}},
    {'name': 'identify_library',
     'description': 'Identify every tagged file in the library at once (no model runs on the audio; about 12 s for '
                    '35,000 files), save AUDIO_IDENTITY.csv and rebuild the category catalogue, so category searches '
                    'and pick_sounds also find files whose names say nothing. Run it after tagging.',
     'inputSchema': {'type': 'object', 'properties': {
         'library': {'type': 'string', 'description': 'Folder of sounds (optional when the server has a default)'}}},
     'annotations': {'readOnlyHint': False, 'destructiveHint': False}},
    {'name': 'describe_sound',
     'description': 'Measure audio files exactly, without any model: length, attack, loudness, brightness, pitch, '
                    'events, loop seam, and plain words for them.',
     'inputSchema': {'type': 'object', 'required': ['paths'], 'properties': {
         'paths': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Full paths of audio files (max 50)'}}},
     'annotations': {'readOnlyHint': True}},
    {'name': 'more_like_these',
     'description': 'Rank the library by closeness to sounds the user approved, away from ones they rejected. Path '
                    'parts are enough ("Door_03"). This is the strongest way to find more of what they like.',
     'inputSchema': {'type': 'object', 'required': ['approved'], 'properties': {
         'approved': {'type': 'array', 'items': {'type': 'string'}},
         'rejected': {'type': 'array', 'items': {'type': 'string'}},
         'avoid': {'type': 'string', 'description': 'Regex of names or labels to drop, e.g. "Speech|Music"'},
         'top': {'type': 'integer', 'description': 'How many results (default 10, max 100)'},
         'library': {'type': 'string'}}},
     'annotations': {'readOnlyHint': True}},
    {'name': 'find_similar',
     'description': 'Find library sounds that sound like reference clips from anywhere: a capture from a game, a '
                    'sound the user found online, a temp track. Give full paths of the clips; it compares audio '
                    'fingerprints, not names. Use identify_sound on the clip to say what it is.',
     'inputSchema': {'type': 'object', 'required': ['files'], 'properties': {
         'files': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Full paths of reference clips (max 10)'},
         'avoid': {'type': 'string', 'description': 'Regex of names or labels to drop, e.g. "Speech|Music"'},
         'min_seconds': {'type': 'number', 'description': 'Shortest acceptable length'},
         'top': {'type': 'integer', 'description': 'How many results (default 10, max 100)'},
         'library': {'type': 'string'}}},
     'annotations': {'readOnlyHint': True}},
    {'name': 'listen_page',
     'description': 'Open a local page in the user\'s browser that shows only the sounds you picked, so they can '
                    'play each one and like or reject it. Returns the link to give the user. Then call get_picks.',
     'inputSchema': {'type': 'object', 'required': ['paths'], 'properties': {
         'paths': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Library paths to audition (max 200)'},
         'title': {'type': 'string', 'description': 'What the sounds are for, shown on the page'},
         'open': {'type': 'boolean', 'description': 'Open the page in the browser now (default true)'},
         'library': {'type': 'string'}}},
     'annotations': {'readOnlyHint': False, 'destructiveHint': False}},
    {'name': 'get_picks',
     'description': 'Read what the user liked and rejected (with their notes), for one listen page or the whole '
                    'library. Liked sounds are their choice; never propose a rejected one again.',
     'inputSchema': {'type': 'object', 'properties': {
         'listen_id': {'type': 'string', 'description': 'From listen_page; omit for every verdict in the library'},
         'library': {'type': 'string'}}},
     'annotations': {'readOnlyHint': True}},
    {'name': 'export_sounds',
     'description': 'Copy chosen sounds into a game or project folder: trims silence, normalises level, converts '
                    'format, names files {category}_{name}_{nn}, writes MANIFEST.csv and SOUND_EVENTS.json (files grouped '
                    'into game events), and for Godot one random-variation resource per event. Never changes originals.',
     'inputSchema': {'type': 'object', 'required': ['paths', 'out'], 'properties': {
         'paths': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Library paths to export'},
         'out': {'type': 'string', 'description': 'Full path of the folder to write to (outside the library)'},
         'format': {'type': 'string', 'enum': ['wav16', 'wav24', 'ogg'], 'description': 'Default wav16'},
         'lufs': {'type': 'number', 'description': 'Loudness target for files of 3 s or more (default: peak -1 dBTP)'},
         'category': {'type': 'string', 'description': 'Category word for the file names'},
         'event': {'type': 'string', 'description': 'Game sound these files are variations of, e.g. door_open; '
                                                    'SOUND_EVENTS.json groups files by event'},
         'engine': {'type': 'string', 'enum': ['none', 'godot'],
                    'description': 'godot: also write one AudioStreamRandomizer .tres per event (out must be inside '
                                   'the Godot project)'},
         'library': {'type': 'string'}}},
     'annotations': {'readOnlyHint': False, 'destructiveHint': False}},
    {'name': 'make_loop',
     'description': 'Make a seamless loop from a library sound that does not loop (rain, wind, room tone, engine): '
                    'keeps the steadiest part and crossfades its end into its start. The result is checked by '
                    'machine (seam, level, clipping); ok false means it could not loop, with the reason.',
     'inputSchema': {'type': 'object', 'required': ['file', 'out'], 'properties': {
         'file': {'type': 'string', 'description': 'Library path, or a unique part of one'},
         'out': {'type': 'string', 'description': 'Full path of the folder to write to (outside the library)'},
         'seconds': {'type': 'number', 'description': 'Length of the section to loop (default: all of it)'},
         'library': {'type': 'string'}}},
     'annotations': {'readOnlyHint': False, 'destructiveHint': False}},
    {'name': 'make_variations',
     'description': 'Make variations of a one-shot (footstep, impact, UI click) so a game never repeats the same '
                    'file: small pitch, tone and level changes, each checked for clipping, level and being distinct.',
     'inputSchema': {'type': 'object', 'required': ['file', 'out'], 'properties': {
         'file': {'type': 'string', 'description': 'Library path, or a unique part of one'},
         'out': {'type': 'string', 'description': 'Full path of the folder to write to (outside the library)'},
         'count': {'type': 'integer', 'minimum': 1, 'maximum': 12, 'description': 'Default 4'},
         'semitones': {'type': 'number', 'description': 'Widest pitch shift either way (default 2)'},
         'library': {'type': 'string'}}},
     'annotations': {'readOnlyHint': False, 'destructiveHint': False}},
]


class Tools:
    def __init__(self, default_root=None):
        self.default = default_root
        self.service = None
        self.browsers = {}  # library root -> (process, url)
        self.lock = threading.Lock()

    def _service(self):
        if self.service is None:
            from search_service import Service
            self.service = Service()
        return self.service

    def _resolve(self, root, paths):
        """Library-relative paths for exact paths or unique parts of one."""
        from audio_search import Index
        index = self._service().index(root)
        known = set(index.paths)
        out, problems = [], []
        for want in paths:
            key = str(want).replace('\\', '/')
            with contextlib.suppress(ValueError):
                key = Path(want).resolve().relative_to(root).as_posix()
            if key in known:
                out.append(key)
                continue
            matches = [p for p in index.paths if key.casefold() in p.casefold()]
            if len(matches) == 1:
                out.append(matches[0])
            else:
                problems.append(f'{want}: {len(matches)} files match')
        if problems:
            raise ValueError('; '.join(problems))
        return out

    # ------------------------------------------------------------------------------------------- tools

    def library_status(self, args):
        from audio_search import Index  # noqa: F401  (import errors surface here, not mid-search)
        from library_metadata import metadata_directory
        root = _library(args, self.default)
        meta = metadata_directory(root)
        index = self._service().index(root)
        status = {}
        for s in index.status:
            status[s] = status.get(s, 0) + 1
        verdicts = self._verdicts(meta)
        liked = sum(1 for v in verdicts.values() if v.get('verdict') == 'like')
        rejected = sum(1 for v in verdicts.values() if v.get('verdict') == 'reject')
        tagged = status.get('recognised', 0)
        measured = (root / 'AUDIO_DESCRIPTORS.csv').exists()
        todo = []
        if tagged < len(index.paths):
            todo.append(f'Tag the library: python {HERE / "audio_tag.py"} tag --root "{root}"')
        if not measured:
            todo.append(f'Measure it: python {HERE / "audio_describe.py"} describe --root "{root}"')
        return {'library': str(root), 'files': len(index.paths), 'recognised': tagged, 'by_status': status,
                'measured': measured, 'liked': liked, 'rejected': rejected,
                'to_do': todo or ['Nothing: the library is ready.']}

    def search_sounds(self, args):
        import audio_search
        root = _library(args, self.default)
        top = _int(args.get('top'), 10, 1, 100)
        query = str(args.get('query') or '').strip()
        if not query:
            raise ValueError('Give a query, e.g. "short wooden door slam"')
        result = self._service().run({'command': 'find', 'root': str(root), 'query': query, 'top': top})
        verdicts = self._verdicts(self._service().index(root).metadata_root)
        rows = result.get('results', result.get('candidates', []))
        for r in rows[:top] if isinstance(rows, list) else []:
            v = verdicts.get(r.get('path', ''), {})
            if v.get('verdict'):
                r['user_verdict'] = v['verdict']
        return result

    def identify_sound(self, args):
        import audio_identify
        paths = [str(p) for p in (args.get('paths') or [])][:50]
        if not paths:
            raise ValueError('Give at least one path')
        if args.get('library') or (self.default and not all(Path(p).is_absolute() and Path(p).is_file() for p in paths)):
            root = _library(args, self.default)
            return self._service().run({'command': 'identify', 'root': str(root), 'paths': paths})
        taxonomy, byid, catids, means = audio_identify._categories()
        return audio_identify.fresh([Path(p) for p in paths], catids, means, taxonomy, byid)

    def pick_sounds(self, args):
        root = _library(args, self.default)
        brief = str(args.get('brief') or '').strip()
        if not brief:
            raise ValueError('Give a brief, e.g. "short wooden door slam"')

        def number(key):
            value = args.get(key)
            return float(value) if isinstance(value, (int, float)) and value > 0 else None
        exclude = self._resolve(root, [str(p) for p in args.get('exclude') or []]) if args.get('exclude') else []
        return self._service().run({'command': 'pick', 'root': str(root), 'brief': brief,
                                    'count': _int(args.get('count'), 1, 1, 20), 'min_seconds': number('min_seconds'),
                                    'max_seconds': number('max_seconds'), 'loop': bool(args.get('loop')),
                                    'avoid': [str(w) for w in args.get('avoid') or []], 'exclude': exclude})

    def pick_sound_list(self, args):
        root = _library(args, self.default)
        cues = []
        for cue in (args.get('cues') or [])[:50]:
            cue = {'brief': cue} if isinstance(cue, str) else dict(cue)
            if not str(cue.get('brief') or '').strip():
                continue
            cues.append({'brief': str(cue['brief']).strip(), 'count': _int(cue.get('count'), 1, 1, 20),
                         'min_seconds': cue.get('min_seconds') if isinstance(cue.get('min_seconds'), (int, float)) else None,
                         'max_seconds': cue.get('max_seconds') if isinstance(cue.get('max_seconds'), (int, float)) else None,
                         'loop': bool(cue.get('loop')), 'avoid': [str(w) for w in cue.get('avoid') or []]})
        if not cues:
            raise ValueError('Give at least one cue with a brief')
        return self._service().run({'command': 'pick_list', 'root': str(root), 'items': cues})

    def identify_library(self, args):
        import audio_identify
        import recall_tags
        root = _library(args, self.default)
        started = time.time()
        index = self._service().index(root)
        cards = audio_identify.identify_all(root, index=index)
        path = audio_identify.write_identity(root, cards, metadata_root=index.metadata_root)
        counts = {}
        for card in cards:
            counts[card['confidence']] = counts.get(card['confidence'], 0) + 1
        catalogue = None
        if index.metadata_root == root and (root / 'AUDIO_TAGS.csv').exists():
            catalogue = str(recall_tags.build(root, progress=lambda m: None)[0])
        return {'files': len(cards), 'seconds': round(time.time() - started, 1), 'confidence': counts,
                'saved': str(path), 'catalogue': catalogue or 'not rebuilt (the library is not tagged here yet)'}

    def describe_sound(self, args):
        import numpy as np
        import audio_describe
        out = {}
        for p in [str(p) for p in (args.get('paths') or [])][:50]:
            try:
                m = audio_describe.describe_file(Path(p))
                table = {k: np.array([audio_describe._float(m.get(k))]) for k in audio_describe.FIELDS}
                table['centroid_pct'] = np.array([np.nan])
                out[p] = {**m, 'words': audio_describe.words_for(table, 0)}
            except Exception as exc:
                out[p] = {'error': str(exc)}
        return out

    def more_like_these(self, args):
        root = _library(args, self.default)
        approved = [str(p) for p in args.get('approved') or []]
        if not approved:
            raise ValueError('Give at least one approved sound')
        return self._service().run({'command': 'like', 'root': str(root), 'approved': approved,
                                    'rejected': [str(p) for p in args.get('rejected') or []],
                                    'avoid': args.get('avoid'), 'top': _int(args.get('top'), 10, 1, 100)})

    def find_similar(self, args):
        root = _library(args, self.default)
        files = [str(Path(f).expanduser().resolve()) for f in (args.get('files') or [])][:10]
        if not files:
            raise ValueError('Give the full path of at least one reference clip')
        minimum = args.get('min_seconds')
        return self._service().run({'command': 'like', 'root': str(root), 'approved': [], 'files': files,
                                    'avoid': args.get('avoid'), 'top': _int(args.get('top'), 10, 1, 100),
                                    'min_seconds': float(minimum) if isinstance(minimum, (int, float)) else 0})

    def listen_page(self, args):
        root = _library(args, self.default)
        paths = self._resolve(root, [str(p) for p in args.get('paths') or []][:200])
        if not paths:
            raise ValueError('Give the sounds to listen to')
        meta = self._service().index(root).metadata_root
        listen_id = secrets.token_hex(8)
        folder = meta / 'AUDIO_VISUALS' / 'listen'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'{listen_id}.json').write_text(json.dumps(
            {'title': str(args.get('title') or '')[:200], 'paths': paths, 'created': time.strftime('%Y-%m-%dT%H:%M:%S')},
            ensure_ascii=False), encoding='utf-8')
        url = self._browser(root) + f'?listen={listen_id}'
        if args.get('open', True):
            import webbrowser
            with contextlib.suppress(Exception):
                webbrowser.open(url)
        return {'url': url, 'listen_id': listen_id, 'sounds': len(paths),
                'tell_the_user': 'Open the link, press the down arrow to play each sound, A to like and R to reject, '
                                 'then tell me when you are done.'}

    def get_picks(self, args):
        root = _library(args, self.default)
        from library_metadata import metadata_directory
        meta = metadata_directory(root)
        verdicts = self._verdicts(meta)
        paths = None
        if args.get('listen_id'):
            listen_id = str(args['listen_id'])
            if not all(c in '0123456789abcdef' for c in listen_id) or not listen_id:
                raise ValueError('Unknown listen_id')
            paths = json.loads((meta / 'AUDIO_VISUALS' / 'listen' / f'{listen_id}.json').read_text(encoding='utf-8'))['paths']
        keys = paths if paths is not None else list(verdicts)
        pick = lambda kind: [{'path': p, 'note': verdicts[p].get('note', '')} for p in keys
                             if verdicts.get(p, {}).get('verdict') == kind]
        liked, rejected = pick('like'), pick('reject')
        out = {'liked': liked, 'rejected': rejected}
        if paths is not None:
            out['not_judged'] = [p for p in paths if not verdicts.get(p, {}).get('verdict')]
        return out

    def export_sounds(self, args):
        import export_sfx
        root = _library(args, self.default)
        paths = self._resolve(root, [str(p) for p in args.get('paths') or []])
        out = Path(str(args.get('out') or '')).expanduser()
        if not out.is_absolute():
            raise ValueError('Give the full path of the folder to export to')
        lufs = args.get('lufs')
        rows = export_sfx.export(root, paths, out, fmt=args.get('format') or 'wav16',
                                 mode='lufs' if lufs is not None else 'peak', lufs=float(lufs if lufs is not None else -18),
                                 category=(args.get('category') or '').strip() or None,
                                 event=(args.get('event') or '').strip() or None, engine=args.get('engine') or 'none')
        result = {'out': str(out.resolve()), 'files': [r['output_file'] for r in rows],
                  'manifest': str(out.resolve() / 'MANIFEST.csv'), 'events': str(out.resolve() / export_sfx.EVENTS_FILE)}
        if (args.get('engine') or 'none') == 'godot':
            result['godot'] = sorted(f'{r["event"]}.tres' for r in {r['event']: r for r in rows}.values())
        return result

    def make_loop(self, args):
        import audio_make
        root, out = self._made(args)
        file = self._resolve(root, [str(args.get('file') or '')])[0]
        seconds = args.get('seconds')
        return audio_make.loop(root, file, out, float(seconds) if seconds else None)

    def make_variations(self, args):
        import audio_make
        root, out = self._made(args)
        file = self._resolve(root, [str(args.get('file') or '')])[0]
        return audio_make.variations(root, file, out, int(args.get('count') or 4), float(args.get('semitones') or 2.0))

    def _made(self, args):
        root = _library(args, self.default)
        out = Path(str(args.get('out') or '')).expanduser()
        if not out.is_absolute():
            raise ValueError('Give the full path of the folder to write to')
        return root, out

    # ------------------------------------------------------------------------------------------- helpers

    @staticmethod
    def _verdicts(meta):
        try:
            return json.loads((Path(meta) / 'AUDIO_VERDICTS.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}

    def _browser(self, root):
        """One local sound browser per library, started on first use and kept for this session."""
        with self.lock:
            known = self.browsers.get(str(root))
            if known and known[0].poll() is None:
                return known[1]
            process = subprocess.Popen([sys.executable, str(HERE / 'sound_browser.py'), '--root', str(root), '--no-open',
                                        '--port', os.environ.get('UAP_BROWSER_PORT', '8790')],
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                       text=True, encoding='utf-8')
            line = process.stdout.readline()  # "Sound browser on http://127.0.0.1:PORT/ for ..."
            url = next((w for w in line.split() if w.startswith('http://127.0.0.1:')), None)
            if not url:
                process.kill()
                raise RuntimeError('The sound browser did not start')
            self.browsers[str(root)] = (process, url)
            return url

    def close(self):
        for process, _ in self.browsers.values():
            with contextlib.suppress(Exception):
                process.terminate()


# ----------------------------------------------------------------------------------------------- protocol

def handle(message, tools):
    """One JSON-RPC message in, one response (or None for a notification) out."""
    method, mid = message.get('method'), message.get('id')
    if mid is None:
        return None  # notifications (initialized, cancelled) need no answer
    params = message.get('params') or {}
    try:
        if method == 'initialize':
            asked = params.get('protocolVersion')
            return _ok(mid, {'protocolVersion': asked if asked in PROTOCOLS else PROTOCOLS[0],
                             'capabilities': {'tools': {'listChanged': False}},
                             'serverInfo': {'name': NAME, 'title': 'Ultimate Audio Partner', 'version': VERSION},
                             'instructions': INSTRUCTIONS})
        if method == 'ping':
            return _ok(mid, {})
        if method == 'tools/list':
            return _ok(mid, {'tools': TOOLS})
        if method == 'tools/call':
            name, args = params.get('name'), params.get('arguments') or {}
            if name not in {t['name'] for t in TOOLS}:
                return _error(mid, -32602, f'Unknown tool: {name}')
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    result = getattr(tools, name)(args)
            except SystemExit as exc:
                return _ok(mid, _content({'error': str(exc)}, True))
            except Exception as exc:  # a tool failure is a result the agent can read and act on
                return _ok(mid, _content({'error': f'{type(exc).__name__}: {exc}'}, True))
            return _ok(mid, _content(result, False))
        if method in ('resources/list', 'prompts/list'):
            return _ok(mid, {method.split('/')[0]: []})
        return _error(mid, -32601, f'Method not found: {method}')
    except Exception as exc:
        return _error(mid, -32603, str(exc))


def _content(result, failed):
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, default=str)
    return {'content': [{'type': 'text', 'text': text}], 'isError': failed}


def _ok(mid, result):
    return {'jsonrpc': '2.0', 'id': mid, 'result': result}


def _error(mid, code, text):
    return {'jsonrpc': '2.0', 'id': mid, 'error': {'code': code, 'message': text}}


def serve(root):
    out = sys.stdout
    sys.stdout = sys.stderr  # anything else that prints goes to the log, never into the protocol
    tools = Tools(root)
    if root and os.environ.get('UAP_MCP_WARM', 'on') != 'off':
        def warm():  # load the index and models while the agent is still reading the tool list
            with contextlib.suppress(Exception), contextlib.redirect_stdout(sys.stderr):
                tools._service().run({'command': 'warm', 'root': str(root)})
        threading.Thread(target=warm, daemon=True).start()
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                answer = _error(None, -32700, 'Parse error')
            else:
                answer = ([a for a in (handle(m, tools) for m in message) if a] or None) if isinstance(message, list) \
                    else handle(message, tools)
            if answer:
                out.write(json.dumps(answer, ensure_ascii=False, default=str) + '\n')
                out.flush()
    finally:
        tools.close()


# ----------------------------------------------------------------------------------------------- self-test

def check():
    """Drive the real server process over stdio against a small synthetic library (no model needed)."""
    import tempfile
    import numpy as np
    import soundfile as sf
    with tempfile.TemporaryDirectory(prefix='uap-mcp-') as d:
        root = Path(d) / 'lib'
        (root / 'UI').mkdir(parents=True)
        sr = 48000
        t = np.arange(int(sr * .3)) / sr
        for i in range(3):
            sf.write(root / 'UI' / f'click_{i}.wav', (np.sin(2 * np.pi * (800 + 200 * i) * t) * np.exp(-t * 30) * .5).astype('float32'), sr)
        sf.write(root / 'rain_loop.wav', (np.random.default_rng(0).standard_normal(sr * 2) * .1).astype('float32'), sr)
        env = dict(os.environ, UAP_CACHE=str(Path(d) / 'cache'), UAP_CACHE_ROOT=str(Path(d) / 'state'),
                   UAP_SERVICE='off', UAP_MCP_WARM='off', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--root', str(root)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, encoding='utf-8', env=env)
        counter = iter(range(1, 1000))

        def call(method, params=None, notify=False):
            body = {'jsonrpc': '2.0', 'method': method, **({'params': params} if params is not None else {})}
            if not notify:
                body['id'] = next(counter)
            proc.stdin.write(json.dumps(body) + '\n')
            proc.stdin.flush()
            if notify:
                return None
            answer = json.loads(proc.stdout.readline())
            assert answer['jsonrpc'] == '2.0' and answer['id'] == body['id'], answer
            return answer

        def tool(name, **args):
            answer = call('tools/call', {'name': name, 'arguments': args})['result']
            return json.loads(answer['content'][0]['text']), answer['isError']

        try:
            init = call('initialize', {'protocolVersion': '2025-06-18', 'capabilities': {},
                                       'clientInfo': {'name': 'check', 'version': '0'}})['result']
            assert init['protocolVersion'] == '2025-06-18' and init['serverInfo']['name'] == NAME, init
            assert 'tools' in init['capabilities'] and init['instructions']
            call('notifications/initialized', notify=True)
            assert call('ping')['result'] == {}
            names = [t['name'] for t in call('tools/list')['result']['tools']]
            assert names == [t['name'] for t in TOOLS] and len(names) == 14, names
            for t in TOOLS:
                assert t['description'] and t['inputSchema']['type'] == 'object', t['name']
            assert call('nope')['error']['code'] == -32601
            assert call('tools/call', {'name': 'nope', 'arguments': {}})['error']['code'] == -32602
            unknown = call('initialize', {'protocolVersion': '1999-01-01'})['result']['protocolVersion']
            assert unknown == PROTOCOLS[0], unknown

            measured, failed = tool('describe_sound', paths=[str(root / 'UI' / 'click_0.wav'), str(root / 'missing.wav')])
            assert not failed and 'short' in measured[str(root / 'UI' / 'click_0.wav')]['words'], measured
            assert 'error' in measured[str(root / 'missing.wav')]
            status, failed = tool('library_status')
            assert not failed and status['files'] == 4 and status['recognised'] == 0, status
            assert any('audio_tag.py' in x for x in status['to_do']), status
            bad, failed = tool('library_status', library=str(root / 'nowhere'))
            assert failed and 'does not exist' in bad['error'], bad
            empty, failed = tool('search_sounds', query='  ')
            assert failed and 'query' in empty['error']
            nofile, failed = tool('find_similar', files=[str(root / 'nope.wav')])
            assert failed and 'not a file' in nofile['error'], nofile
            empty, failed = tool('pick_sound_list', cues=[{'brief': ' '}])
            assert failed and 'cue' in empty['error'], empty
            empty, failed = tool('pick_sounds', brief='')
            assert failed and 'brief' in empty['error']
            whole, failed = tool('identify_library')
            assert not failed and whole['files'] == 4 and whole['confidence'] == {'unknown': 4}, whole
            assert Path(whole['saved']).name == 'AUDIO_IDENTITY.csv' and Path(whole['saved']).exists(), whole

            # A listen page: list file, browser link, and picks read back from the user's verdicts.
            page, failed = tool('listen_page', paths=['click_1', 'rain_loop'], title='Menu clicks', open=False)
            assert not failed and page['sounds'] == 2 and page['url'].startswith('http://127.0.0.1:'), page
            import urllib.request
            listen = json.loads(urllib.request.urlopen(page['url'].split('?')[0] + 'api/listen?id=' + page['listen_id'],
                                                       timeout=10).read())
            assert listen == {'title': 'Menu clicks', 'paths': ['UI/click_1.wav', 'rain_loop.wav']}, listen
            html = urllib.request.urlopen(page['url'], timeout=10).read().decode()
            assert 'loadListen' in html and 'listenbanner' in html
            ambiguous, failed = tool('listen_page', paths=['click'], open=False)
            assert failed and '3 files match' in ambiguous['error'], ambiguous
            from library_metadata import metadata_directory
            (metadata_directory(root) / 'AUDIO_VERDICTS.json').write_text(json.dumps(
                {'UI/click_1.wav': {'verdict': 'like', 'note': 'crisp'}, 'UI/click_2.wav': {'verdict': 'reject'}}))
            picks, failed = tool('get_picks', listen_id=page['listen_id'])
            assert not failed and picks == {'liked': [{'path': 'UI/click_1.wav', 'note': 'crisp'}], 'rejected': [],
                                            'not_judged': ['rain_loop.wav']}, picks
            everything, _ = tool('get_picks')
            assert [r['path'] for r in everything['rejected']] == ['UI/click_2.wav'], everything
            bad, failed = tool('get_picks', listen_id='../../etc')
            assert failed, bad

            out = Path(d) / 'game'
            exported, failed = tool('export_sounds', paths=['click_1'], out=str(out), category='ui')
            assert not failed and len(exported['files']) == 1 and (out / 'MANIFEST.csv').exists(), exported
            assert (root / 'UI' / 'click_1.wav').exists()
            (Path(d) / 'proj').mkdir()
            (Path(d) / 'proj' / 'project.godot').write_text('config_version=5\n', encoding='utf-8')
            godot, failed = tool('export_sounds', paths=['click_1'], out=str(Path(d) / 'proj' / 'sfx'), event='click',
                                 engine='godot')
            assert not failed and godot['godot'] == ['click.tres'], godot
            assert 'res://sfx/click_' in (Path(d) / 'proj/sfx/click.tres').read_text(encoding='utf-8')
            made, failed = tool('make_loop', file='rain_loop', out=str(Path(d) / 'made'))
            assert not failed and made['ok'] and Path(made['file']).exists(), made
            varied, failed = tool('make_variations', file='click_1', out=str(Path(d) / 'made'), count=3)
            assert not failed and varied['ok'] and len(varied['variations']) == 3, varied
            inside, failed = tool('make_loop', file='rain_loop', out=str(root / 'made'))
            assert failed and 'outside the library' in inside['error'], inside
            relative, failed = tool('export_sounds', paths=['click_1'], out='game')
            assert failed and 'full path' in relative['error']

            # A batch and a malformed line keep the stream in step.
            proc.stdin.write('not json\n')
            proc.stdin.flush()
            assert json.loads(proc.stdout.readline())['error']['code'] == -32700
        finally:
            proc.stdin.close()
            proc.wait(timeout=20)
    print('mcp_server check: PASS (protocol, 14 tools, bulk identify, listen page round trip, export, loop, variations)')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog='Example: python scripts/mcp_server.py --root D:/MySounds',
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', nargs='?', choices=('check',), help='"check" runs the protocol self-test')
    parser.add_argument('--root', type=Path, default=os.environ.get('UAP_LIBRARY'),
                        help='default sound library, so agents need not name it (or set UAP_LIBRARY)')
    a = parser.parse_args()
    if a.command == 'check':
        return check()
    serve(Path(a.root).expanduser().resolve() if a.root else None)


if __name__ == '__main__':
    main()
