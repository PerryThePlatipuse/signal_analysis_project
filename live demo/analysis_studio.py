#!/usr/bin/env python3
"""Local BLE ECG acquisition, file-based gallery, and ECG model inference."""
import argparse
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from ecg_studio.gallery import Gallery
from ecg_studio.models import CNN_DIR, WEIGHTS
from ecg_studio.page import load_page

ROOT = Path(__file__).resolve().parent
database = Path.home() / 'ECG-Studio-Database'
listen_port = 8766
token = secrets.token_urlsafe(32)
lock = threading.RLock()


page = load_page()
extra = (ROOT / 'studio_analysis.html').read_text().replace('__TOKEN__', token)
page = page.replace('</head>', '<meta name="color-scheme" content="light"></head>').replace('</main>', extra + '</main>')
page = page.replace('</body>', '<script src="/analysis.js"></script></body>')


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content, mime='application/json; charset=utf-8'):
        if not isinstance(content, bytes):
            content = json.dumps(content, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/':
            self.respond(200, page.encode(), 'text/html; charset=utf-8')
        elif path == '/analysis.js':
            self.respond(200, (ROOT / 'studio_analysis.js').read_bytes(), 'text/javascript; charset=utf-8')
        elif path == '/local/status':
            with lock:
                cnn_available = (CNN_DIR / 'model.pt').is_file() and (CNN_DIR / 'training.json').is_file()
                self.respond(200, {
                    'database': str(database),
                    'people': Gallery(database).index()['people'],
                    'model_available': cnn_available,
                    'models': {'cnn': cnn_available, 'founder': WEIGHTS.is_file()},
                })
        else:
            self.respond(404, {'error': 'Not found'})

    def do_POST(self):
        global database
        origin = self.headers.get('Origin', '')
        if origin not in (f'http://localhost:{listen_port}', f'http://127.0.0.1:{listen_port}') or self.headers.get('X-Studio-Token') != token:
            return self.respond(403, {'error': 'Доступ запрещён'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 12_000_000:
                raise ValueError('Некорректный размер запроса.')
            payload = json.loads(self.rfile.read(length))
            with lock:
                if self.path == '/local/database':
                    path = str(payload.get('path', '')).strip()
                    if not path or not Path(path).expanduser().is_absolute():
                        raise ValueError('Укажите полный путь к папке.')
                    previous = database
                    database = Path(path).expanduser().resolve()
                    if database.exists() and not database.is_dir():
                        database = previous
                        raise ValueError('Указанный путь не является папкой.')
                    try:
                        data = Gallery(database).index()
                    except Exception:
                        database = previous
                        raise
                    result = {'database': str(database), 'people': data['people']}
                elif self.path == '/local/enroll':
                    result = Gallery(database).enroll(payload)
                elif self.path == '/local/identify':
                    result = Gallery(database).identify(payload)
                elif self.path == '/local/recording':
                    result = Gallery(database).get_recording(payload)
                else:
                    return self.respond(404, {'error': 'Not found'})
            self.respond(200, result)
        except (ValueError, OSError) as exc:
            self.respond(400, {'error': str(exc)})
        except Exception as exc:
            print('Ошибка обработки:', repr(exc), flush=True)
            self.respond(500, {'error': 'Ошибка модели или базы. Подробности в терминале.'})
    def log_message(self, fmt, *values):
        pass


def main():
    global database, listen_port
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=database)
    parser.add_argument('--listen', type=int, default=listen_port)
    args = parser.parse_args()
    database = args.database.expanduser().resolve()
    listen_port = args.listen
    print(f'Откройте в Google Chrome: http://localhost:{listen_port}/?ble=1\nБаза: {database}\nДля остановки нажмите Ctrl+C.', flush=True)
    try:
        ThreadingHTTPServer(('127.0.0.1', listen_port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
