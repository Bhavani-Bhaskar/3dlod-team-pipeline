"""Run the existing sensor-aware algorithm on a reviewed, approved export only."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys

import numpy as np


def _algorithm():
    training_root = Path(__file__).resolve().parents[2] / 'training'
    if not (training_root / 'training_lib' / 'sensor_aware_augment.py').exists():
        raise ValueError('The local training library is unavailable; augmentation cannot run')
    if str(training_root) not in sys.path:
        sys.path.insert(0, str(training_root))
    from training_lib.sensor_aware_augment import (AugmentationConfig, AugmentationError,
        augment_frame, build_tree_exemplar)
    return AugmentationConfig, AugmentationError, augment_frame, build_tree_exemplar


def augment_training_export(source, destination, *, config=None, progress=None):
    """Create an independent package; test and validation frames are byte-for-byte copies."""
    source, destination = Path(source), Path(destination)
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest.get('format') != '3dlod-lidar-training-v1':
        raise ValueError('Choose a completed 3DLOD LiDAR training export')
    approved = json.loads((source / 'approved_tree_exemplars.json').read_text())['exemplars']
    if not approved:
        raise ValueError('No current, human-approved training-split Trees exemplars are in this export')
    Config, AugmentationError, augment_frame, build_exemplar = _algorithm()
    cfg = Config.from_mapping(config or {})
    training_ids = {item['id'] for item in manifest['frames'] if item['split'] == 'train'}
    exemplars = []
    for item in approved:
        identifier = f"{item['source_record']}/{item['source_frame']}"
        if identifier not in training_ids:
            raise ValueError('An approved exemplar points outside the training split')
        cloud_path = source / item['points']
        values = np.fromfile(cloud_path, dtype='<f4')
        if values.size % 4:
            raise ValueError(f'Invalid exemplar point cloud: {item["candidate"]}')
        label = json.loads((source / 'labels' / item['source_record'] /
                            f"{item['source_frame']}.json").read_text())
        try:
            exemplar = build_exemplar(values.reshape(-1, 4),
                {**item['box'], 'status': 'accepted'}, item['sensor_to_processing'],
                item['candidate'], source_record=item['source_record'],
                source_frame=item['source_frame'], source_ground_plane=label.get('ground_plane'))
        except AugmentationError as error:
            raise ValueError(f'Approved exemplar {item["candidate"]} is unusable: {error}') from error
        exemplars.append(exemplar)
    destination.mkdir(parents=True, exist_ok=False)
    generator = np.random.default_rng(cfg.seed)
    decisions = []
    result_entries = []
    for index, entry in enumerate(manifest['frames'], 1):
        source_cloud = source / entry['points']
        source_labels = source / entry['labels']
        target_cloud = destination / entry['points']
        target_labels = destination / entry['labels']
        target_cloud.parent.mkdir(parents=True, exist_ok=True)
        target_labels.parent.mkdir(parents=True, exist_ok=True)
        if entry['split'] != 'train':
            shutil.copyfile(source_cloud, target_cloud)
            shutil.copyfile(source_labels, target_labels)
            result_entries.append(dict(entry))
            if progress:progress(index, len(manifest['frames']))
            continue
        values = np.fromfile(source_cloud, dtype='<f4')
        if values.size % 4:
            raise ValueError(f'Invalid point cloud in export: {entry["id"]}')
        label = json.loads(source_labels.read_text())
        record = entry['id'].split('/')[0]
        transform = manifest['recordings'][record].get('sensor_to_processing')
        if transform is None:
            raise ValueError(f'Sensor transform missing for {entry["id"]}')
        eligible = [exemplar for exemplar in exemplars
                    if f'{exemplar.source_record}/{exemplar.source_frame}' != entry['id']]
        boxes = [{**box, 'status': 'accepted'} for box in label['boxes']]
        if cfg.skip_frames_with_trees and any(box['class'] == 'Trees' for box in boxes):
            new_cloud, new_boxes, frame_decisions = values.reshape(-1, 4), boxes, []
        else:
            new_cloud, new_boxes, frame_decisions = augment_frame(values.reshape(-1, 4),
                boxes, eligible, transform, label.get('ground_plane'), cfg,
                target_frame_id=entry['id'], rng=generator)
        np.asarray(new_cloud, dtype='<f4').reshape(-1, 4).tofile(target_cloud)
        label['boxes'] = [{key: value for key, value in box.items() if key != 'status'}
                          for box in new_boxes]
        target_labels.write_text(json.dumps(label, indent=2, allow_nan=False) + '\n')
        decisions.append({'frame': entry['id'], 'decisions': [decision.as_dict() for decision in frame_decisions]})
        result_entries.append({**entry, 'augmented': any(decision.accepted for decision in frame_decisions),
                               'boxes': len(label['boxes'])})
        if progress:progress(index, len(manifest['frames']))
    shutil.copyfile(source / 'splits.json', destination / 'splits.json')
    shutil.copyfile(source / 'approved_tree_exemplars.json', destination / 'approved_tree_exemplars.json')
    (destination / 'augmentation_manifest.jsonl').write_text(
        ''.join(json.dumps(row, allow_nan=False) + '\n' for row in decisions))
    result_manifest = deepcopy(manifest)
    result_manifest.update(format='3dlod-lidar-training-augmented-v1',
        augmentation={'source_export': str(source.resolve()), 'config': cfg.__dict__,
                      'approved_exemplar_count': len(exemplars),
                      'augmented_train_frames': sum(bool(row.get('augmented')) for row in result_entries)},
        frames=result_entries)
    (destination / 'manifest.json').write_text(json.dumps(result_manifest, indent=2, allow_nan=False) + '\n')
    return {'path': str(destination.resolve()), 'frames': len(result_entries),
            'approved_exemplars': len(exemplars),
            'augmented_train_frames': result_manifest['augmentation']['augmented_train_frames']}
