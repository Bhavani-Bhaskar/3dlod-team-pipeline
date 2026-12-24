import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from auto_labeling.workflow_import import LegacyImportIndex


class WorkflowImportTests(unittest.TestCase):
    def test_old_pedestrian_requires_review_timestamp_and_matching_transform(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'Data'
            data.mkdir()
            source = data / 'drive_0.mcap'
            source.write_bytes(b'unchanged source')
            old_root = root / 'safe' / 'records' / 'record0'
            current_root = root / 'cache' / 'records' / 'record0'
            (old_root / 'reviews').mkdir(parents=True)
            current_root.mkdir(parents=True)
            identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
            (old_root / 'index.json').write_text(json.dumps({'identity': {'size': source.stat().st_size,
                'config': {'sensor_to_processing': identity}}, 'cloud': [{'log_ns': 123}]}))
            (old_root / 'manifest.json').write_text(json.dumps({'source': str(source)}))
            (current_root / 'index.json').write_text(json.dumps({'frames': [{'frame': '000005', 'log_time_ns': 123}]}))
            manifest = {'config': {'sensor_to_processing': identity}}
            (current_root / 'manifest.json').write_text(json.dumps(manifest))
            box = {'id': 'person-1', 'class': 'Pedestrian', 'status': 'accepted',
                   'center': [3, 0, 1], 'dimensions': [.6, .5, 1.7], 'yaw': 0.0}
            (old_root / 'reviews' / '000000.json').write_text(json.dumps({'review_complete': True, 'objects': [box]}))
            pedestrian_csv = root / 'ped.csv'
            with pedestrian_csv.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['recording_name', 'file_id', 'frame_number',
                    'box_id', 'label', 'status', 'review_complete', 'center_x', 'center_y', 'center_z',
                    'length', 'width', 'height', 'yaw_radians', 'revision'])
                writer.writeheader()
                writer.writerow({'recording_name': source.name, 'file_id': 'record0', 'frame_number': '0',
                    'box_id': 'person-1', 'label': 'Pedestrian', 'status': 'accepted',
                    'review_complete': 'True', 'center_x': 3, 'center_y': 0, 'center_z': 1,
                    'length': .6, 'width': .5, 'height': 1.7, 'yaw_radians': 0, 'revision': 7})
            class Catalog:
                directory = data
                sources = {'record0': source}
                def root(self, key):return current_root
                def dataset_for(self, key):return 'Data'
            importer = LegacyImportIndex(pedestrian_csv, None, root / 'safe')
            suggestions = importer.frame(Catalog(), 'record0', '000005')
            self.assertEqual(len(suggestions), 1)
            self.assertEqual(suggestions[0]['status'], 'pending')
            self.assertTrue(suggestions[0]['import_provenance']['log_timestamp_match'])
            self.assertEqual(importer.frame(Catalog(), 'record0', '000004'), [])
            manifest['config']['sensor_to_processing'][0][3] = 2
            (current_root / 'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(LegacyImportIndex(pedestrian_csv, None, root / 'safe').frame(
                Catalog(), 'record0', '000005'), [])


if __name__ == '__main__':
    unittest.main()
