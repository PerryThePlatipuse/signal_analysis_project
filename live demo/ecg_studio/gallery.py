"""File-based gallery of ECG recordings and model embeddings."""

import csv
import hashlib
import json
import os
import uuid
from datetime import datetime, timezone

import numpy as np

from ecg_studio.models import embedding, model_id, prepare


def person_id(value):
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError):
        raise ValueError('Некорректный идентификатор человека.')


def fingerprint(rows):
    # Hash waveform values, not the capture timestamp, to detect reused recordings.
    return hashlib.sha256(np.asarray(rows, dtype='<f8')[:, 2].tobytes()).hexdigest()


class Gallery:
    def __init__(self, root):
        self.root = root

    def index(self):
        path = self.root / 'people.json'
        if not path.exists():
            return {'version': 1, 'people': []}
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('version') != 1 or not isinstance(data.get('people'), list):
            raise ValueError('Неизвестный формат базы.')
        return data

    def save_index(self, data):
        self.root.mkdir(parents=True, exist_ok=True)
        temp = self.root / ('people.' + uuid.uuid4().hex + '.tmp')
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temp, self.root / 'people.json')

    def enroll(self, payload):
        key = payload.get('model', 'cnn')
        identity = model_id(key)
        data = self.index()
        chosen = payload.get('person_id')
        name = str(payload.get('name', '')).strip()
        if chosen:
            chosen = person_id(chosen)
            person = next((p for p in data['people'] if p['id'] == chosen), None)
            if not person:
                raise ValueError('Человек не найден в базе.')
        else:
            if not name or len(name) > 100:
                raise ValueError('Введите имя длиной до 100 символов.')
            person = {'id': str(uuid.uuid4()), 'name': name, 'recordings': []}
            data['people'].append(person)
        vector, info = embedding(payload.get('rows'), key)
        rec = str(uuid.uuid4())
        folder = self.root / 'people' / person['id']
        folder.mkdir(parents=True, exist_ok=True)
        csv_path = folder / (rec + '.csv')
        vector_path = folder / (rec + '.npy')
        try:
            with csv_path.open('x', newline='', encoding='utf-8') as fp:
                writer = csv.writer(fp)
                writer.writerow(['sequence', 'elapsed_us', 'adc_raw'])
                writer.writerows(payload['rows'])
            np.save(vector_path, vector, allow_pickle=False)
            person['recordings'].append({
                'id': rec,
                'created_at': datetime.now(timezone.utc).isoformat(),
                'fingerprint': fingerprint(payload['rows']),
                'model': identity,
                **info,
            })
            self.save_index(data)
        except Exception:
            csv_path.unlink(missing_ok=True)
            vector_path.unlink(missing_ok=True)
            raise
        return {'person': person, 'info': info}

    def identify(self, payload):
        key = payload.get('model', 'cnn')
        identity = model_id(key)
        data = self.index()
        if not data['people']:
            raise ValueError('База пуста. Сначала добавьте запись человека.')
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
                path = self.root / 'people' / person_id(person['id']) / (person_id(item['id']) + '.npy')
                if item.get('model') == identity:
                    v = np.load(path, allow_pickle=False)
                else:
                    # Re-encode the original recording; embeddings from different models
                    # are never compared or written over the existing files.
                    source = self.get_recording({'person_id': person['id'], 'recording_id': item['id']})
                    try:
                        v, _ = embedding(source['rows'], key)
                    except ValueError as exc:
                        raise ValueError(f'Не удалось обработать запись «{person["name"]}»: {exc}') from exc
                if v.shape != vector.shape or not np.isfinite(v).all():
                    raise ValueError('Повреждён вектор в базе.')
                vectors.append(v)
            if vectors:
                mean = np.mean(vectors, axis=0)
                score = float(np.dot(vector, mean / max(np.linalg.norm(mean), 1e-12)))
                results.append({
                    'id': person['id'], 'name': person['name'],
                    'score': round(score, 4), 'recordings': len(vectors),
                })
        if not results:
            raise ValueError('В базе нет совместимых записей.')
        return {'candidates': sorted(results, key=lambda x: x['score'], reverse=True), 'info': info, 'model': key}

    def get_recording(self, payload):
        pid = person_id(payload.get('person_id'))
        rid = person_id(payload.get('recording_id'))
        person = next((p for p in self.index()['people'] if p['id'] == pid), None)
        if not person or not any(item['id'] == rid for item in person['recordings']):
            raise ValueError('Запись не найдена в базе.')
        path = self.root / 'people' / pid / (rid + '.csv')
        with path.open(newline='', encoding='utf-8') as fp:
            reader = csv.DictReader(fp)
            rows = []
            for row in reader:
                if len(rows) >= 150000:
                    raise ValueError('Файл слишком большой.')
                rows.append([int(row['sequence']), int(row['elapsed_us']), float(row['adc_raw'])])
        return {'rows': rows, 'person': person['name']}
