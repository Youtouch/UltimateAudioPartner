"""Keep the search models and library indexes loaded between searches.

A search from the command line normally starts Python, torch and the CLAP model from scratch, then reads every
index file: seconds of work before the first result, repeated for every query. audio_search.py starts this service
on first use and asks it on later calls, so the second search answers in a fraction of a second.

    python scripts/search_service.py start     # usually started for you by audio_search.py
    python scripts/search_service.py status
    python scripts/search_service.py stop

It listens on 127.0.0.1 only, answers only requests carrying the token in its state file, reloads a library when
its index files change, and exits after UAP_SERVICE_IDLE seconds without a request (default 900). Set
UAP_SERVICE=off to keep every search in its own process.
"""
import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
SOURCES = ('AUDIO_TAGS.csv', 'AUDIO_TAGS_clap.f32', 'AUDIO_LEDGER_files.csv', 'AUDIO_DESCRIPTORS.csv',
           'AUDIO_GROUPS.csv', 'AUDIO_NAMES_clap.npz', 'AUDIO_CATEGORY_ALIASES.json', 'UAP_DEMO.json')


def state_file():
    base = Path(os.environ.get('UAP_CACHE') or Path.home() / '.cache' / 'ultimate-audio-partner')
    return base / 'search_service.json'


def code_version():
    """Any change to the search code makes a running service stale."""
    digest = hashlib.sha256()
    for path in sorted(list(HERE.glob('*.py')) + list((HERE.parent / 'tagging').glob('*.py'))
                       + list((HERE.parent / 'tagging').glob('*.json'))):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def library_stamp(root):
    from library_metadata import metadata_directory
    stamps = []
    for folder in sorted({Path(root).resolve(), metadata_directory(root)}):
        for name in SOURCES:
            try:
                stat = (folder / name).stat()
                stamps.append((str(folder), name, stat.st_size, stat.st_mtime_ns))
            except OSError:
                stamps.append((str(folder), name, None, None))
        stamps.extend((str(p), p.stat().st_mtime_ns) for p in sorted(folder.glob('AUDIO_RECALL*.json')))
    return stamps


def enabled():
    return os.environ.get('UAP_SERVICE', 'on').lower() not in ('off', '0', 'no', 'false')


# ------------------------------------------------------------------------------------------------ server side

class Service:
    def __init__(self):
        self.lock = threading.Lock()
        self.libraries = {}  # resolved root -> (stamp, Index)
        self.last = time.time()

    def index(self, root):
        from audio_search import Index
        key = str(Path(root).resolve())
        stamp = library_stamp(key)
        cached = self.libraries.get(key)
        if cached is None or cached[0] != stamp:
            index = Index(Path(key))
            self.libraries[key] = (library_stamp(key), index)  # after the build, which may write the name cache
        return self.libraries[key][1]

    def run(self, request):
        import audio_search
        self.last = time.time()
        with self.lock:
            command, root = request['command'], Path(request.get('root') or '.')
            if command == 'find':
                return audio_search.find_json(root, request['query'], request.get('top', 20),
                                              request.get('precision', .9), index=lambda: self.index(root))
            if command == 'like' and request.get('files'):
                return audio_search.like_files(self.index(root), request['files'], request.get('rejected_files') or [],
                                               request.get('avoid'), request.get('min_seconds', 0), request.get('top', 20))
            if command == 'like':
                return audio_search.like(self.index(root), request['approved'], request.get('rejected', []),
                                         request.get('avoid'), request.get('min_seconds', 0), request.get('top', 20),
                                         exact=request.get('exact', False))
            if command == 'identify':
                import audio_identify
                return audio_identify.identify_library(root, request['paths'], index=self.index(root))
            if command == 'pick':
                import audio_pick
                return audio_pick.pick(root, request['brief'], request.get('count', 1), request.get('min_seconds'),
                                       request.get('max_seconds'), request.get('loop', False), request.get('avoid') or [],
                                       request.get('exclude') or [], index=self.index(root))
            if command == 'pick_list':
                import audio_pick
                return audio_pick.pick_list(root, request['items'], index=self.index(root))
            if command == 'ping':
                return {'pong': True}
            if command == 'warm':
                self.index(root)
                if not audio_search.demo_library(root):
                    audio_search.warm_models()
                    import audio_identify
                    audio_identify._categories()  # UCS category vectors: embedded once per machine, then from disk
                return {'warm': True}
            raise ValueError(f'unknown command {command!r}')


def serve(idle):
    service, token, version = Service(), secrets.token_urlsafe(24), code_version()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.headers.get('X-UAP-Token') != token:
                self.send_error(403)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
                if body.get('command') == 'stop':
                    result, status = {'stopping': True}, 200
                    threading.Thread(target=server.shutdown, daemon=True).start()
                else:
                    result, status = {'result': service.run(body)}, 200
            except SystemExit as exc:  # the CLI's own "no match" messages
                result, status = {'exit': str(exc)}, 200
            except Exception as exc:
                result, status = {'error': f'{type(exc).__name__}: {exc}'}, 200  # the client reports it
            data = json.dumps(result).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    path = state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'port': server.server_address[1], 'token': token, 'pid': os.getpid(),
                                     'version': version, 'started': time.time()}), encoding='utf-8')
    if os.name != 'nt':
        os.chmod(temporary, 0o600)
    temporary.replace(path)

    def watchdog():
        while True:
            time.sleep(5)
            if time.time() - service.last > idle:
                server.shutdown()
                return
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        try:
            if json.loads(path.read_text(encoding='utf-8')).get('pid') == os.getpid():
                path.unlink()
        except (OSError, ValueError):
            pass


# ------------------------------------------------------------------------------------------------ client side

def _state():
    try:
        return json.loads(state_file().read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _post(state, body, timeout):
    request = Request(f"http://127.0.0.1:{state['port']}/", data=json.dumps(body).encode('utf-8'),
                      headers={'Content-Type': 'application/json', 'X-UAP-Token': state['token']})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _alive(state):
    try:
        return _post(state, {'command': 'ping'}, 2).get('result', {}).get('pong') is True
    except (OSError, ValueError, AttributeError):
        return False


def start(wait=120):
    """Start a service in the background and wait until it answers. Returns its state, or None."""
    old = _state()
    if old and old.get('version') == code_version() and _alive(old):
        return old
    if old:
        stop()
    command = [sys.executable, str(Path(__file__).resolve()), 'serve']
    flags = {}
    if os.name == 'nt':
        flags['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS | subprocess.CREATE_NO_WINDOW
    else:
        flags['start_new_session'] = True
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, cwd=str(HERE), **flags)
    deadline = time.time() + wait
    while time.time() < deadline:
        state = _state()
        if state and state.get('pid') == process.pid and _alive(state):
            return state
        if process.poll() is not None:
            return None
        time.sleep(0.05)
    return None


def stop():
    state = _state()
    if not state:
        return False
    try:
        _post(state, {'command': 'stop'}, 5)
    except Exception:
        pass
    try:
        state_file().unlink()
    except OSError:
        pass
    return True


def ask(body, timeout=600):
    """The service's answer, starting it if needed; None means run in this process instead."""
    if not enabled():
        return None
    state = _state()
    if not (state and state.get('version') == code_version() and _alive(state)):
        state = start()
        if state is None:
            return None
        print('NOTE search service started: later searches reuse its loaded models; it stops after '
              f'{int(os.environ.get("UAP_SERVICE_IDLE", 900)) // 60} idle minutes (UAP_SERVICE=off disables it).',
              file=sys.stderr, flush=True)
    try:
        answer = _post(state, body, timeout)
    except Exception:
        return None
    if 'error' in answer:
        raise RuntimeError('search service: ' + answer['error'])
    if 'exit' in answer:
        raise SystemExit(answer['exit'])
    return answer['result']


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog='Example: python scripts/search_service.py status')
    parser.add_argument('command', choices=('start', 'status', 'stop', 'serve'),
                        help='start it, show whether it runs, stop it, or serve in this process (used by start)')
    parser.add_argument('--warm', type=Path, help='with start: load this library and the models now')
    a = parser.parse_args()
    if a.command == 'serve':
        return serve(float(os.environ.get('UAP_SERVICE_IDLE', 900)))
    if a.command == 'start':
        state = start()
        if state and a.warm:
            _post(state, {'command': 'warm', 'root': str(a.warm.resolve())}, 600)
        print(json.dumps({'running': bool(state), 'port': state and state['port']}))
    elif a.command == 'status':
        state = _state()
        print(json.dumps({'running': bool(state and _alive(state)),
                          'current': bool(state and state.get('version') == code_version()),
                          'pid': state and state.get('pid')}))
    else:
        print(json.dumps({'stopped': stop()}))


if __name__ == '__main__':
    sys.path.insert(0, str(HERE))
    main()
