"""Exercise the local HTTP API with an isolated gallery."""
import json
import math
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def samples(rate):
    return [
        [i, i * 4000, 2048 + 130 * math.sin(2 * math.pi * rate * i / 250) ** 11
         + 12 * math.sin(4 * math.pi * rate * i / 250)]
        for i in range(3000)
    ]


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            cls.port = sock.getsockname()[1]
        cls.base = f'http://127.0.0.1:{cls.port}'
        cls.server = subprocess.Popen(
            [sys.executable, 'analysis_studio.py', '--listen', str(cls.port), '--database', cls.tmp.name],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(150):
            try:
                with urllib.request.urlopen(cls.base + '/?ble=1', timeout=1) as response:
                    cls.page = response.read().decode()
                break
            except OSError:
                if cls.server.poll() is not None:
                    raise RuntimeError('Server exited during startup')
                time.sleep(.1)
        else:
            cls.server.terminate()
            cls.server.wait(timeout=5)
            cls.tmp.cleanup()
            raise RuntimeError('Server did not start')
        cls.token = re.search(r'data-token="([^"]+)"', cls.page).group(1)

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        cls.server.wait(timeout=5)
        cls.tmp.cleanup()

    def post(self, path, payload, origin=None):
        request = urllib.request.Request(
            self.base + path, data=json.dumps(payload).encode(),
            headers={'Content-Type': 'application/json', 'X-Studio-Token': self.token,
                     'Origin': origin or f'http://localhost:{self.port}'},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    def test_page_contains_single_analysis_panel(self):
        self.assertEqual(self.page.count('id="analysis-studio"'), 1)
        self.assertIn('id="graph-shift"', self.page)
        script = (ROOT / 'studio_analysis.js').read_text(encoding='utf-8')
        element_ids = set(re.findall(r"\bel\('([^']+)'\)", script))
        page_ids = set(re.findall(r'\bid="([^"]+)"', self.page))
        self.assertEqual(element_ids - page_ids, set())
        with urllib.request.urlopen(self.base + '/local/status') as response:
            status = json.load(response)
        self.assertIsInstance(status['people'], list)
        self.assertTrue(status['models']['cnn'])

    def test_enrollment_and_comparison(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.post('/local/enroll', {}, origin='https://example.com')
        self.assertEqual(error.exception.code, 403)
        result = self.post('/local/enroll', {'name': 'Test', 'model': 'cnn', 'rows': samples(1.2)})
        person = result['person']
        recording_id = person['recordings'][0]['id']
        loaded = self.post('/local/recording', {'person_id': person['id'], 'recording_id': recording_id})
        self.assertEqual(len(loaded['rows']), 3000)
        match = self.post('/local/identify', {'model': 'cnn', 'rows': samples(1.21)})
        self.assertEqual(match['candidates'][0]['id'], person['id'])
        self.assertEqual(match['model'], 'cnn')


if __name__ == '__main__':
    unittest.main()
