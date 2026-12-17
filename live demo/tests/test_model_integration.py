"""Checks the delivered CNN and compatibility with ECGFounder gallery records."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_saved_argv = sys.argv
try:
    sys.argv = ['analysis_studio.py']
    import analysis_studio as studio
finally:
    sys.argv = _saved_argv


def samples(rate=1.2):
    times = np.arange(3000) / 250
    adc = 2048 + 130 * np.sin(2 * np.pi * rate * times) ** 11 + 12 * np.sin(2 * np.pi * (2 * rate) * times)
    return [[int(i), int(i * 4000), float(value)] for i, value in enumerate(adc)]


class ModelIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_database = studio.database
        studio.database = Path(self.tmp.name)

    def tearDown(self):
        studio.database = self.old_database
        self.tmp.cleanup()

    def test_cnn_embedding_matches_reference_checkpoint(self):
        # Reference output from teammate's ECGEncoder and prepare_signal on 250 Hz data.
        vector, info = studio.embedding(samples(), 'cnn')
        self.assertEqual(vector.shape, (64,))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1.0, places=5)
        np.testing.assert_allclose(vector[:5], [-0.09108314, 0.08652071, -0.11108845, -0.16974604, 0.06466141], rtol=1e-4, atol=1e-5)
        self.assertEqual(info['samples'], 3000)

    def test_cnn_reencodes_founder_gallery_without_modifying_it(self):
        person = studio.enroll({'name': 'Example', 'rows': samples(), 'model': 'cnn'})['person']
        gallery = studio.index()
        record = gallery['people'][0]['recordings'][0]
        record['model'] = 'ecgfounder-1lead-6edba00'
        # A legacy ECGFounder vector has a different dimensionality.
        np.save(studio.database / 'people' / person['id'] / (record['id'] + '.npy'), np.ones(1024, dtype=np.float32))
        studio.save_index(gallery)
        original = {p.relative_to(studio.database): p.read_bytes() for p in studio.database.rglob('*') if p.is_file()}
        result = studio.identify({'rows': samples(1.21), 'model': 'cnn'})
        self.assertEqual(result['model'], 'cnn')
        self.assertEqual(result['candidates'][0]['id'], person['id'])
        after = {p.relative_to(studio.database): p.read_bytes() for p in studio.database.rglob('*') if p.is_file()}
        self.assertEqual(original, after)
        with self.assertRaisesRegex(ValueError, 'уже есть в базе'):
            studio.identify({'rows': samples(), 'model': 'cnn'})

    def test_rejects_unknown_model(self):
        with self.assertRaisesRegex(ValueError, 'Неизвестная модель'):
            studio.embedding(samples(), 'unknown')


if __name__ == '__main__':
    unittest.main()
