"""Signal preparation and ECG model inference."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, find_peaks, sosfiltfilt

from vendor.ecgfounder.net1d import Net1D

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / 'models/ecgfounder-1lead.pth'
CNN_DIR = ROOT / 'ecg-demo-cnn'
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
