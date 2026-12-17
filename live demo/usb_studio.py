#!/usr/bin/env python3
"""Local USB bridge for the ECG Studio page. No third-party dependencies."""
import argparse
import collections
import glob
import json
import os
import select
import termios
import threading
import time
import tty
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

parser = argparse.ArgumentParser(description='ECG Studio USB bridge')
parser.add_argument('--port', help='Serial port (default: first /dev/cu.usbmodem*)')
parser.add_argument('--listen', type=int, default=8765, help='Local HTTP port')
args = parser.parse_args()
ports = sorted(glob.glob('/dev/cu.usbmodem*'))
port = args.port or (ports[0] if ports else None)
if not port:
    raise SystemExit('Плата не найдена. Укажите последовательный порт: --port /dev/cu.usbmodem...')
fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
tty.setraw(fd)
attrs = termios.tcgetattr(fd)
attrs[4] = attrs[5] = termios.B115200
termios.tcsetattr(fd, termios.TCSANOW, attrs)
items = collections.deque(maxlen=4096)
mutex = threading.Lock()
state = {'next': 0, 'missed': 0, 'recording': False, 'received': 0.0}

def reader():
    pending = b''
    while True:
        ready, _, _ = select.select([fd], [], [], 1)
        if not ready:
            continue
        try:
            chunk = os.read(fd, 8192)
        except OSError:
            break
        if not chunk:
            time.sleep(.1)
            continue
        pending += chunk
        lines = pending.split(b'\n')
        pending = lines.pop()[-256:]
        for line in lines:
            try:
                parts = line.strip().split(b',')
                if len(parts) != 6 or parts[0] != b'S':
                    continue
                seq, us, adc, rec, missed = map(int, parts[1:])
                with mutex:
                    if items and seq < items[-1][0]:
                        items.clear()
                    items.append([seq, us, adc, rec])
                    state.update(next=seq+1, missed=missed, recording=bool(rec), received=time.monotonic())
            except ValueError:
                pass
threading.Thread(target=reader, daemon=True).start()
header = Path(__file__).parent / 'firmware/ECG_StickS3/page.h'
page = header.read_text().split('R"PAGE(', 1)[1].rsplit(')PAGE";', 1)[0].encode()

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content, mime):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers()
        self.wfile.write(content)
    def do_GET(self):
        url = urlparse(self.path)
        if url.path == '/':
            self.respond(200, page, 'text/html; charset=utf-8')
        elif url.path == '/api/data':
            try: start = int(parse_qs(url.query).get('after', ['0'])[0])
            except ValueError: start = 0
            with mutex:
                if time.monotonic() - state['received'] > 3:
                    self.respond(503, b'No serial data', 'text/plain'); return
                oldest = items[0][0] if items else state['next']
                lost = max(0, oldest - start)
                chosen = [s for s in items if s[0] >= max(start, oldest)][:400]
                end = chosen[-1][0] + 1 if chosen else state['next']
                obj = dict(next=end, lost=lost, missed=state['missed'], recording=state['recording'], samples=chosen)
            self.respond(200, json.dumps(obj).encode(), 'application/json')
        else: self.respond(404, b'Not found', 'text/plain')
    def do_POST(self):
        url = urlparse(self.path)
        if url.path != '/api/record':
            self.respond(400, 'Настройка Wi-Fi доступна через сеть платы'.encode(), 'text/plain; charset=utf-8'); return
        value = parse_qs(url.query).get('on', ['0'])[0]
        os.write(fd, b'1' if value == '1' else b'0')
        self.respond(200, b'OK', 'text/plain')
    def log_message(self, fmt, *values):
        pass

print(f'USB: {port}\nОткройте в браузере http://127.0.0.1:{args.listen}\nДля остановки нажмите Ctrl+C.', flush=True)
try:
    ThreadingHTTPServer(('127.0.0.1', args.listen), Handler).serve_forever()
except KeyboardInterrupt:
    pass
finally:
    os.close(fd)
