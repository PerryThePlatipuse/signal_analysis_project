#!/usr/bin/env python3
"""Serve the device interface from localhost for Chrome Web Bluetooth."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser

header = Path(__file__).parent / 'firmware/ECG_StickS3/page.h'
page = header.read_text().split('R"PAGE(', 1)[1].rsplit(')PAGE";', 1)[0].encode()
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(page)))
        self.end_headers()
        self.wfile.write(page)
    def log_message(self, fmt, *values):
        pass
url = 'http://localhost:8766/?ble=1'
print('Откройте в Google Chrome:', url, '\nДля остановки нажмите Ctrl+C.', flush=True)
try:
    ThreadingHTTPServer(('127.0.0.1', 8766), Handler).serve_forever()
except KeyboardInterrupt:
    pass
