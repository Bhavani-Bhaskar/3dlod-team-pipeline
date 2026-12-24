import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from auto_labeling.live_export import materialize
from auto_labeling.workflow_export import boundary_exclusions, export_dataset, preview_export, suggest_split


class _Catalog:
    def __init__(self, root):
        self.root_dir = root
        self.sources = {}
        for number in range(3):
            key = f'record{number}'
            source = root / f'drive_{number}.mcap'
            source.write_bytes(f'original recording {number}'.encode())
            self.sources[key] = source
            cache = self.root(key)
            (cache / 'proposals').mkdir(parents=True)
            (cache / 'training' / 'velodyne').mkdir(parents=True)
            frames = []
            for frame_number in range(8):
                frame = f'{frame_number:06d}'
                frames.append({'frame': frame})
                box = {'id': f'box-{number}-{frame}', 'class': 'Trees' if frame_number % 2 else 'Pedestrian',
                       'status': 'pending', 'center': [4.0, 0.0, 1.0],
                       'dimensions': [0.8, 0.7, 2.0], 'yaw': 0.0}
                (cache / 'proposals' / f'{frame}.json').write_text(json.dumps({
                    'frame': frame, 'objects': [box], 'review_complete': False}))
                cloud = np.zeros((30, 4), dtype='<f4')
                if number == 0 and frame_number == 1:
                    cloud[:, :3] = [4, 0, 1]
                    cloud[:, 0] += np.linspace(-.2, .2, 30)
                cloud.tofile(cache / 'training' / 'velodyne' / f'{frame}.bin')
            (cache / 'manifest.json').write_text(json.dumps({'frames': frames,
                'config': {'classes': ['Pedestrian', 'Trees'],
                           'sensor_to_processing': np.eye(4).tolist()}}))

    def root(self, key):
        return self.root_dir / 'cache' / key

    def dataset_names(self):
        return ['Data']

    def _dataset_keys(self, name):
        return list(self.sources)

    def preparation_state(self, key):
        return {'state': 'ready'}


class _Store:
    def __init__(self, catalog):
        self.catalog = catalog

    def snapshot(self, key):
        reviews = []
        for frame_number in range(8):
            frame = f'{frame_number:06d}'
            proposal = json.loads((self.catalog.root(key) / 'proposals' / f'{frame}.json').read_text())
            proposal['objects'][0]['status'] = 'accepted'
            proposal.update(review_complete=True, revision=1, reviewer='alice')
            reviews.append(proposal)
        return reviews

    def progress(self, key):
        return {f'{number:06d}': True for number in range(8)}

    def tree_audits(self):
        return {'record0.000001.box-0-000001': {
            'status': 'approved', 'record': 'record0', 'frame': '000001',
            'box_id': 'box-0-000001', 'reviewer': 'alice', 'reviewed_at': 1.0,
            'box': {'center': [4.0, 0.0, 1.0], 'dimensions': [0.8, 0.7, 2.0], 'yaw': 0.0}}}


class WorkflowExportTests(unittest.TestCase):
    def test_recording_blocks_buffers_and_original_hashes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = _Catalog(root)
            store = _Store(catalog)
            original = {key: hashlib.sha256(source.read_bytes()).hexdigest()
                        for key, source in catalog.sources.items()}
            prepared_hash = hashlib.sha256((catalog.root('record0') / 'training' / 'velodyne' / '000001.bin').read_bytes()).hexdigest()
            split = suggest_split(catalog.sources)
            self.assertEqual(split, {'train': ['record0'], 'validation': ['record1'], 'test': ['record2']})
            excluded = boundary_exclusions({key: {'name': source.name,
                'frames': [f'{number:06d}' for number in range(8)]}
                for key, source in catalog.sources.items()}, split, 2)
            self.assertEqual(excluded['record0'], {'000006', '000007'})
            self.assertEqual(excluded['record1'], {'000000', '000001', '000006', '000007'})
            preview, _, _ = preview_export(catalog, store, 'Data', buffer_frames=2)
            self.assertEqual([preview['counts'][part]['frames'] for part in ('train', 'validation', 'test')], [6, 4, 6])
            result = export_dataset(catalog, store, 'Data', root / 'export', buffer_frames=2)
            self.assertEqual(result['frames'], 16)
            self.assertEqual(json.loads((root / 'export' / 'approved_tree_exemplars.json').read_text())['exemplars'][0]['source_frame'], '000001')
            splits = json.loads((root / 'export' / 'splits.json').read_text())
            self.assertEqual(len(splits['frames']['validation']), 4)
            label = json.loads((root / 'export' / 'labels' / 'record0' / '000000.json').read_text())
            self.assertEqual(label['boxes'][0]['class'], 'Pedestrian')
            self.assertEqual({key: hashlib.sha256(source.read_bytes()).hexdigest()
                              for key, source in catalog.sources.items()}, original)
            self.assertEqual(hashlib.sha256((catalog.root('record0') / 'training' / 'velodyne' / '000001.bin').read_bytes()).hexdigest(), prepared_hash)

    def test_augmented_copy_keeps_held_out_data_identical(self):
        from auto_labeling.workflow_augment import augment_training_export
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            catalog = _Catalog(root)
            export_dataset(catalog, _Store(catalog), 'Data', root / 'export', buffer_frames=2)
            result = augment_training_export(root / 'export', root / 'augmented',
                config={'num_trees_per_frame': 1, 'seed': 11})
            self.assertEqual(result['approved_exemplars'], 1)
            again = augment_training_export(root / 'export', root / 'augmented_again',
                config={'num_trees_per_frame': 1, 'seed': 11})
            self.assertEqual(result['augmented_train_frames'], again['augmented_train_frames'])
            self.assertEqual((root / 'augmented' / 'augmentation_manifest.jsonl').read_bytes(),
                             (root / 'augmented_again' / 'augmentation_manifest.jsonl').read_bytes())
            splits = json.loads((root / 'export' / 'splits.json').read_text())['frames']
            for part in ('validation', 'test'):
                for identifier in splits[part]:
                    path = Path('points') / f'{identifier}.bin'
                    self.assertEqual((root / 'export' / path).read_bytes(),
                                     (root / 'augmented' / path).read_bytes())

    def test_lidar_only_review_materializes_without_camera(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / 'prepared'
            (root / 'reviews').mkdir(parents=True)
            (root / 'points').mkdir()
            np.savez(root / 'points' / '000000.npz', points=np.array([[1, 2, 3, .5]], dtype=np.float32))
            review = {'frame': '000000', 'revision': 1, 'review_complete': True,
                      'camera': {'available': False}, 'objects': [
                          {'id': 'tree-1', 'class': 'Trees', 'status': 'accepted',
                           'center': [1, 2, 3], 'dimensions': [1, 1, 2], 'yaw': 0}]}
            result = materialize(root, Path(tmp) / 'output', review)
            self.assertTrue(result['ready'])
            self.assertFalse(result['kitti_ready'])
            label = json.loads((Path(tmp) / 'output' / 'training' / 'lidar_labels' / '000000.json').read_text())
            self.assertEqual(label['labels'][0]['class'], 'Trees')
            review['revision'] = 2
            review['camera'] = {'available': True, 'overlay_available': True}
            retried = materialize(root, Path(tmp) / 'output', review)
            self.assertTrue(retried['ready'])
            self.assertFalse(retried['kitti_ready'])
            self.assertEqual((Path(tmp) / 'output' / 'ImageSets' / 'train.txt').read_text(), '')


if __name__ == '__main__':
    unittest.main()
