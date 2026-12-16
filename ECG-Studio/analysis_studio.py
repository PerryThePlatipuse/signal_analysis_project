#!/usr/bin/env python3
"""Local BLE ECG acquisition, file-based gallery, and ECG model inference."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import secrets
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt, find_peaks
from vendor.ecgfounder.net1d import Net1D

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'models/ecgfounder-1lead.pth'
CNN_DIR = ROOT / 'ecg-demo-cnn'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--database', type=Path, default=Path.home() / 'ECG-Studio-Database')
parser.add_argument('--listen', type=int, default=8766)
args = parser.parse_args()
database = args.database.expanduser().resolve()
token = secrets.token_urlsafe(32)
lock = threading.RLock()
models = {}


class ECGEncoder(torch.nn.Module):
    """Architecture of the teammate's ECGEncoder, from ecg/neural.py."""
    def __init__(self, classes, embedding_size):
        super().__init__()
        self.layers = torch.nn.ModuleList([
            torch.nn.Conv1d(1, 16, 15, stride=2, padding=7),
            torch.nn.Conv1d(16, 32, 11, stride=2, padding=5),
            torch.nn.Conv1d(32, 64, 9, stride=2, padding=4),
        ])
        self.projection = torch.nn.Linear(128, embedding_size)
        self.classifier = torch.nn.Linear(embedding_size, classes)

    def encode(self, signal, lengths):
        x = signal[:, None, :]
        for layer in self.layers:
            x = layer(x).relu()
            lengths = (lengths + 1) // 2
            keep = torch.arange(x.shape[-1], device=x.device)[None, :] < lengths[:, None]
            x = x * keep[:, None, :]
        average = x.sum(dim=-1) / lengths[:, None]
        maximum = x.amax(dim=-1)
        return self.projection(torch.cat([average, maximum], dim=1))


def model_id(key):
    if key == 'founder':
        return 'ecgfounder-1lead-6edba00'
    if key != 'cnn':
        raise ValueError('Неизвестная модель.')
    weights, config = CNN_DIR / 'model.pt', CNN_DIR / 'training.json'
    if not weights.is_file() or not config.is_file():
        raise ValueError('Не найдены файлы CNN: model.pt и training.json.')
    digest = hashlib.sha256(weights.read_bytes() + config.read_bytes()).hexdigest()[:16]
    return 'ecg-demo-cnn-v1-' + digest


def get_model(key):
    identity = model_id(key)
    if identity not in models and key == 'cnn':
        metadata = json.loads((CNN_DIR / 'training.json').read_text(encoding='utf-8'))
        if (metadata.get('backbone') != 'cnn' or metadata.get('embedding_size') != 64
                or not metadata.get('fixed_window_pooling') or metadata.get('window_seconds') != 4
                or not isinstance(metadata.get('participants'), list) or not metadata['participants']):
            raise ValueError('Конфигурация CNN не поддерживается.')
        net = ECGEncoder(len(metadata['participants']), metadata['embedding_size'])
        net.load_state_dict(torch.load(CNN_DIR / 'model.pt', map_location='cpu', weights_only=True))
        models[identity] = net.eval()
    if identity not in models and key == 'founder':
        if not WEIGHTS.is_file():
            raise ValueError('Файл весов модели не найден. Следуйте инструкции в README.')
        net = Net1D(in_channels=1, base_filters=64, ratio=1,
                    filter_list=[64, 160, 160, 400, 400, 1024, 1024],
                    m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16,
                    stride=2, groups_width=16, n_classes=1, use_bn=False,
                    use_do=False, return_features=True)
        # The published checkpoint contains NumPy scalars in its metadata.
        with torch.serialization.safe_globals([np.dtype, (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'), type(np.dtype('float64'))]):
            state = torch.load(WEIGHTS, map_location='cpu', weights_only=True)['state_dict']
        result = net.load_state_dict({k: v for k, v in state.items() if not k.startswith('dense.')}, strict=False)
        if set(result.missing_keys) != {'dense.weight', 'dense.bias'} or result.unexpected_keys:
            raise ValueError('Веса не соответствуют архитектуре ECGFounder')
        models[identity] = net.eval()
    return models[identity]


def prepare(rows, key='founder'):
    if not isinstance(rows, list) or not 2500 <= len(rows) <= 150000:
        raise ValueError('Нужна запись длительностью не менее 10 секунд (не более 10 минут).')
    a = np.asarray(rows, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError('Неверные данные записи.')
    seq, elapsed, adc = a.T
    if np.any(seq != np.floor(seq)) or np.any(adc < 0) or np.any(adc > 4095):
        raise ValueError('Некорректные отсчёты АЦП.')
    if np.any(np.diff(seq) != 1) or np.any(np.diff(elapsed) <= 0):
        raise ValueError('В записи есть пропуски или сбой времени. Повторите запись.')
    dt = np.diff(elapsed) / 1e6
    rate = 1 / np.median(dt)
    if not 225 <= rate <= 275 or np.max(dt) > .02:
        raise ValueError('Нестабильная частота записи. Повторите замер.')
    duration = (elapsed[-1] - elapsed[0]) / 1e6
    if duration < 9.99:
        raise ValueError('Запишите не менее 10 секунд сигнала.')
    t = (elapsed - elapsed[0]) / 1e6
    fs = 250 if key == 'cnn' else 500
    count = int(duration * fs) + (1 if key == 'cnn' else 0)
    x = np.interp(np.arange(count) / fs, t, adc)
    band = (0.5, 40) if key == 'cnn' else (1, 30)
    filtered = sosfiltfilt(butter(3, band, btype='bandpass', fs=fs, output='sos'), x)
    if np.std(filtered) < 0.1:
        raise ValueError('Сигнал слишком слабый или плоский. Проверьте электроды.')
    qrs = sosfiltfilt(butter(2, (5, 20), btype='bandpass', fs=fs, output='sos'), filtered)
    window = round(.08 * fs)
    energy = np.convolve(np.diff(qrs, prepend=qrs[0]) ** 2, np.ones(window) / window, mode='same')
    peaks, _ = find_peaks(energy, distance=round(.28 * fs), prominence=max(1e-8, .2 * (np.quantile(energy, .98) - np.median(energy))))
    if len(peaks) < 3:
        raise ValueError('Не удалось обнаружить достаточно сердечных циклов. Повторите запись.')
    if key == 'cnn':
        filtered = filtered - np.median(filtered)
        filtered = (filtered / np.sqrt(np.mean(filtered ** 2))).astype(np.float32)
    return filtered, {'duration_seconds': round(duration, 2), 'sample_rate_hz': round(rate, 2), 'samples': len(rows)}


def embedding(rows, key='cnn'):
    model_id(key)
    signal, info = prepare(rows, key)
    net = get_model(key)
    if key == 'cnn':
        width, hop = 1000, 500
        last = max(0, len(signal) - width)
        starts = sorted(set(range(0, last + 1, hop)) | {last})
        vectors = []
        with torch.inference_mode():
            for offset in range(0, len(starts), 32):
                windows = np.stack([signal[start:start + width] for start in starts[offset:offset + 32]])
                values = torch.from_numpy(windows)
                lengths = torch.full((len(windows),), width, dtype=torch.long)
                encoded = torch.nn.functional.normalize(net.encode(values, lengths), dim=1)
                vectors.extend(encoded.numpy())
        vec = np.mean(vectors, axis=0)
        return vec / max(np.linalg.norm(vec), 1e-12), info
    width, hop = 5000, 2500
    starts = list(range(0, len(signal) - width + 1, hop))
    if len(signal) - width not in starts:
        starts.append(len(signal) - width)
    vectors = []
    with torch.inference_mode():
        for start in starts:
            win = signal[start:start+width]
            win = (win - np.mean(win)) / max(np.std(win), 1e-8)
            _, feature = net(torch.from_numpy(win.astype(np.float32))[None, None, :])
            vec = feature[0].numpy()
            vectors.append(vec / max(np.linalg.norm(vec), 1e-12))
    vec = np.mean(vectors, axis=0)
    return vec / max(np.linalg.norm(vec), 1e-12), info


def index():
    f = database / 'people.json'
    if not f.exists(): return {'version': 1, 'people': []}
    data = json.loads(f.read_text(encoding='utf-8'))
    if data.get('version') != 1 or not isinstance(data.get('people'), list):
        raise ValueError('Неизвестный формат базы.')
    return data


def save_index(data):
    database.mkdir(parents=True, exist_ok=True)
    temp = database / ('people.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, database / 'people.json')


def person_id(value):
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError):
        raise ValueError('Некорректный идентификатор человека.')


def fingerprint(rows):
    # Hash waveform values, not the capture timestamp, to detect reused recordings.
    return hashlib.sha256(np.asarray(rows, dtype='<f8')[:, 2].tobytes()).hexdigest()


def enroll(payload):
    key = payload.get('model', 'cnn')
    identity = model_id(key)
    data = index()
    chosen = payload.get('person_id')
    name = str(payload.get('name', '')).strip()
    if chosen:
        chosen = person_id(chosen)
        person = next((p for p in data['people'] if p['id'] == chosen), None)
        if not person: raise ValueError('Человек не найден в базе.')
    else:
        if not name or len(name) > 100: raise ValueError('Введите имя длиной до 100 символов.')
        person = {'id': str(uuid.uuid4()), 'name': name, 'recordings': []}
        data['people'].append(person)
    vector, info = embedding(payload.get('rows'), key)
    rec = str(uuid.uuid4())
    folder = database / 'people' / person['id']
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / (rec + '.csv')
    vector_path = folder / (rec + '.npy')
    try:
        with csv_path.open('x', newline='', encoding='utf-8') as fp:
            writer = csv.writer(fp)
            writer.writerow(['sequence', 'elapsed_us', 'adc_raw'])
            writer.writerows(payload['rows'])
        np.save(vector_path, vector, allow_pickle=False)
        person['recordings'].append({'id': rec, 'created_at': datetime.now(timezone.utc).isoformat(), 'fingerprint': fingerprint(payload['rows']),
                                     'model': identity, **info})
        save_index(data)
    except Exception:
        csv_path.unlink(missing_ok=True)
        vector_path.unlink(missing_ok=True)
        raise
    return {'person': person, 'info': info}


def identify(payload):
    key = payload.get('model', 'cnn')
    identity = model_id(key)
    data = index()
    if not data['people']: raise ValueError('База пуста. Сначала добавьте запись человека.')
    rows = payload.get('rows')
    prepare(rows, key)
    query_hash = fingerprint(rows)
    if any(item.get('fingerprint') == query_hash for person in data['people'] for item in person['recordings']):
        raise ValueError('Эта запись уже есть в базе. Для сравнения сделайте новый замер.')
    vector, info = embedding(rows, key)
    results = []
    for person in data['people']:
        vectors = []
        for item in person['recordings']:
            path = database / 'people' / person_id(person['id']) / (person_id(item['id']) + '.npy')
            if item.get('model') == identity:
                v = np.load(path, allow_pickle=False)
            else:
                # Re-encode the original recording; embeddings from different models
                # are never compared or written over the existing files.
                source = get_recording({'person_id': person['id'], 'recording_id': item['id']})
                try:
                    v, _ = embedding(source['rows'], key)
                except ValueError as exc:
                    raise ValueError(f'Не удалось обработать запись «{person["name"]}»: {exc}') from exc
            if v.shape != vector.shape or not np.isfinite(v).all(): raise ValueError('Повреждён вектор в базе.')
            vectors.append(v)
        if vectors:
            mean = np.mean(vectors, axis=0)
            score = float(np.dot(vector, mean / max(np.linalg.norm(mean), 1e-12)))
            results.append({'id': person['id'], 'name': person['name'], 'score': round(score, 4), 'recordings': len(vectors)})
    if not results: raise ValueError('В базе нет совместимых записей.')
    return {'candidates': sorted(results, key=lambda x: x['score'], reverse=True), 'info': info, 'model': key}


def get_recording(payload):
    pid = person_id(payload.get('person_id'))
    rid = person_id(payload.get('recording_id'))
    person = next((p for p in index()['people'] if p['id'] == pid), None)
    if not person or not any(item['id'] == rid for item in person['recordings']):
        raise ValueError('Запись не найдена в базе.')
    path = database / 'people' / pid / (rid + '.csv')
    with path.open(newline='', encoding='utf-8') as fp:
        reader = csv.DictReader(fp)
        rows = []
        for row in reader:
            if len(rows) >= 150000:
                raise ValueError('Файл слишком большой.')
            rows.append([int(row['sequence']), int(row['elapsed_us']), float(row['adc_raw'])])
    return {'rows': rows, 'person': person['name']}


page = (ROOT / 'firmware/ECG_StickS3/page.h').read_text().split('R"PAGE(', 1)[1].rsplit(')PAGE";', 1)[0]
extra = (ROOT / 'studio_analysis.html').read_text().replace('__TOKEN__', token)
page = page.replace('</head>', '<meta name="color-scheme" content="light"></head>').replace('</main>', extra + '</main>')
page = page.replace('</body>', '<script src="/analysis.js"></script></body>')

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content, mime='application/json; charset=utf-8'):
        if not isinstance(content, bytes): content = json.dumps(content, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Length', str(len(content)))
        self.end_headers(); self.wfile.write(content)
    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/': self.respond(200, page.encode(), 'text/html; charset=utf-8')
        elif path == '/analysis.js': self.respond(200, (ROOT / 'studio_analysis.js').read_bytes(), 'text/javascript; charset=utf-8')
        elif path == '/local/status':
            with lock:
                self.respond(200, {'database': str(database), 'people': index()['people'],
                                   'model_available': (CNN_DIR / 'model.pt').is_file() and (CNN_DIR / 'training.json').is_file(),
                                   'models': {'cnn': (CNN_DIR / 'model.pt').is_file() and (CNN_DIR / 'training.json').is_file(),
                                              'founder': WEIGHTS.is_file()}})
        else: self.respond(404, {'error': 'Not found'})
    def do_POST(self):
        global database
        origin = self.headers.get('Origin', '')
        if origin not in (f'http://localhost:{args.listen}', f'http://127.0.0.1:{args.listen}') or self.headers.get('X-Studio-Token') != token:
            return self.respond(403, {'error': 'Доступ запрещён'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 12_000_000: raise ValueError('Некорректный размер запроса.')
            payload = json.loads(self.rfile.read(length))
            with lock:
                if self.path == '/local/database':
                    path = str(payload.get('path', '')).strip()
                    if not path or not Path(path).expanduser().is_absolute(): raise ValueError('Укажите полный путь к папке.')
                    previous = database
                    database = Path(path).expanduser().resolve()
                    if database.exists() and not database.is_dir():
                        database = previous
                        raise ValueError('Указанный путь не является папкой.')
                    try: data = index()
                    except Exception:
                        database = previous
                        raise
                    result = {'database': str(database), 'people': data['people']}
                elif self.path == '/local/enroll': result = enroll(payload)
                elif self.path == '/local/identify': result = identify(payload)
                elif self.path == '/local/recording': result = get_recording(payload)
                else: return self.respond(404, {'error': 'Not found'})
            self.respond(200, result)
        except (ValueError, OSError, json.JSONDecodeError) as exc: self.respond(400, {'error': str(exc)})
        except Exception as exc:
            print('Ошибка обработки:', repr(exc), flush=True)
            self.respond(500, {'error': 'Ошибка модели или базы. Подробности в терминале.'})
    def log_message(self, fmt, *values): pass

if __name__ == '__main__':
    print(f'Откройте в Google Chrome: http://localhost:{args.listen}/?ble=1\nБаза: {database}\nДля остановки нажмите Ctrl+C.', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.listen), Handler).serve_forever()
