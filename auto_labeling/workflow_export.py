"""Read-only review validation and versioned, recording-block LiDAR export.

The exporter never changes MCAPs, prepared frames, SQLite reviews, or legacy
CSVs. A completed review is the only source of training labels.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np

from .review import validate_review
from .storage import load_points


DEFAULT_CLASSES = ('Pedestrian', 'Trees')


def _record_sort(item):
    value = item[1]
    name = value.name if isinstance(value, Path) else value['name']
    match = re.search(r'_(\d+)\.mcap$', name, re.IGNORECASE)
    return (name[:match.start()] if match else name, int(match.group(1)) if match else 10**9, name)


def suggest_split(records):
    """Offer recording-level splits; never randomize neighbouring frames."""
    ordered = sorted(records.items(), key=_record_sort)
    if len(ordered) < 3:
        return None
    numbered = {int(match.group(1)): key for key, source in ordered
                if (match := re.search(r'_(\d+)\.mcap$', source.name, re.IGNORECASE))}
    if len(ordered) == 13 and set(numbered) == set(range(13)):
        return {'train': [numbered[i] for i in (0, 1, 2, 3, 4, 7, 10, 11, 12)],
                'validation': [numbered[i] for i in (5, 6)],
                'test': [numbered[i] for i in (8, 9)]}
    count = len(ordered)
    test_start = max(2, count - max(1, round(count * .15)))
    validation_start = max(1, test_start - max(1, round(count * .15)))
    return {'train': [key for key, _ in ordered[:validation_start]],
            'validation': [key for key, _ in ordered[validation_start:test_start]],
            'test': [key for key, _ in ordered[test_start:]]}


def validate_split(split, records):
    keys = set(records)
    if not isinstance(split, dict) or set(split) != {'train', 'validation', 'test'}:
        raise ValueError('Split must define train, validation, and test recordings')
    seen = []
    for name in ('train', 'validation', 'test'):
        part = split[name]
        if not isinstance(part, list) or not part or not all(isinstance(key, str) for key in part):
            raise ValueError(f'{name} needs at least one recording')
        seen.extend(part)
    if len(seen) != len(set(seen)) or set(seen) != keys:
        raise ValueError('Each dataset recording must occur in exactly one split')
    return split


def boundary_exclusions(records, split, buffer_frames=20):
    """Drop frames on both sides of every adjacent cross-split boundary."""
    if type(buffer_frames) is not int or not 0 <= buffer_frames <= 500:
        raise ValueError('Boundary buffer must be an integer from 0 to 500 frames')
    owners = {key: part for part, keys in split.items() for key in keys}
    ordered = [key for key, _ in sorted(records.items(), key=_record_sort)]
    excluded = {key: set() for key in records}
    for first, second in zip(ordered, ordered[1:]):
        if owners[first] == owners[second]:
            continue
        first_frames = records[first]['frames']
        second_frames = records[second]['frames']
        excluded[first].update(first_frames[-buffer_frames:] if buffer_frames else [])
        excluded[second].update(second_frames[:buffer_frames])
    return excluded


def collect_records(catalog, store, dataset, classes=DEFAULT_CLASSES):
    if dataset not in catalog.dataset_names():
        raise ValueError('Dataset folder not found')
    records = {}
    for key in catalog._dataset_keys(dataset):
        source = catalog.sources[key]
        state = catalog.preparation_state(key)
        if state['state'] != 'ready':
            raise ValueError(f'{source.name} is not fully prepared')
        root = catalog.root(key)
        manifest = json.loads((root / 'manifest.json').read_text())
        progress = store.progress(key)
        completed = {}
        other_classes = Counter()
        for review in store.snapshot(key):
            frame = review.get('frame')
            if not review.get('review_complete') or not progress.get(frame):
                continue
            proposal = root / 'proposals' / f'{frame}.json'
            if not proposal.exists():
                raise ValueError(f'Completed review {source.name}:{frame} lacks its original proposal')
            validated = validate_review(review, json.loads(proposal.read_text()), manifest['config']['classes'])
            accepted = [box for box in validated['objects'] if box['status'] == 'accepted']
            outside = [box['class'] for box in accepted if box['class'] not in classes]
            if outside:
                other_classes.update(outside)
                continue  # Do not turn an out-of-scope object into a false negative.
            completed[frame] = review
        frames = [str(frame['frame']) for frame in manifest.get('frames', [])]
        records[key] = {'name': source.name, 'source': str(source.resolve()),
                        'source_size': source.stat().st_size,
                        'source_mtime_ns': source.stat().st_mtime_ns,
                        'root': root, 'frames': frames, 'completed': completed,
                        'excluded_other_classes': dict(other_classes),
                        'config_sha256': manifest.get('config_sha256'),
                        'sensor_to_processing': manifest.get('config', {}).get('sensor_to_processing'),
                        'topics': manifest.get('selected_topics') or manifest.get('topics')}
    return records


def preview_export(catalog, store, dataset, split=None, buffer_frames=20, classes=DEFAULT_CLASSES):
    records = collect_records(catalog, store, dataset, classes)
    if split is None:
        split = suggest_split({key: catalog.sources[key] for key in records})
        if split is None:
            raise ValueError('At least three prepared recordings are needed for separate training, validation, and test sets')
    split = validate_split(split, records)
    excluded = boundary_exclusions(records, split, buffer_frames)
    counts = {part: {'frames': 0, 'boxes': {name: 0 for name in classes}} for part in split}
    for part, keys in split.items():
        for key in keys:
            for frame, review in records[key]['completed'].items():
                if frame in excluded[key]:
                    continue
                counts[part]['frames'] += 1
                for box in review['objects']:
                    if box['status'] == 'accepted' and box['class'] in classes:
                        counts[part]['boxes'][box['class']] += 1
    warnings = []
    for part, values in counts.items():
        if values['frames'] == 0:
            warnings.append(f'{part} has no completed frames after boundary buffering')
        for class_name, count in values['boxes'].items():
            if count == 0:
                warnings.append(f'{part} has no reviewed {class_name} boxes')
    excluded_count = sum(len(frames) for frames in excluded.values())
    incomplete = sum(len(record['frames']) - len(record['completed']) for record in records.values())
    return {'dataset': dataset, 'classes': list(classes), 'split': split, 'counts': counts,
            'buffer_frames': buffer_frames, 'buffered_frames': excluded_count,
            'unreviewed_or_excluded_frames': incomplete, 'warnings': warnings}, records, excluded


def export_dataset(catalog, store, dataset, destination, split=None, buffer_frames=20,
                   classes=DEFAULT_CLASSES, progress=None):
    preview, records, excluded = preview_export(catalog, store, dataset, split, buffer_frames, classes)
    if any(preview['counts'][part]['frames'] == 0 for part in preview['split']):
        raise ValueError('Each split needs completed frames after boundary buffering')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'points').mkdir()
    (destination / 'labels').mkdir()
    entries = []
    total = sum(value['frames'] for value in preview['counts'].values())
    for part, keys in preview['split'].items():
        for key in keys:
            record = records[key]
            (destination / 'points' / key).mkdir(exist_ok=True)
            (destination / 'labels' / key).mkdir(exist_ok=True)
            for frame in record['frames']:
                if frame in excluded[key] or frame not in record['completed']:
                    continue
                review = record['completed'][frame]
                source_bin = record['root'] / 'training' / 'velodyne' / f'{frame}.bin'
                target_bin = destination / 'points' / key / f'{frame}.bin'
                if source_bin.exists():
                    shutil.copyfile(source_bin, target_bin)
                else:
                    points = np.asarray(load_points(record['root'], frame), dtype=np.float32)
                    xyzi = np.zeros((len(points), 4), dtype='<f4')
                    xyzi[:, :min(4, points.shape[1])] = points[:, :min(4, points.shape[1])]
                    target_bin.write_bytes(xyzi.tobytes())
                boxes = [{'id': box['id'], 'class': box['class'], 'center': box['center'],
                          'dimensions': box['dimensions'], 'yaw': box['yaw'],
                          'reviewer': review.get('reviewer'), 'revision': review.get('revision'),
                          'source': box.get('class_source') or box.get('source') or 'reviewed',
                          'flags': box.get('flags', []),
                          'import_provenance': box.get('import_provenance')}
                         for box in review['objects'] if box['status'] == 'accepted' and box['class'] in classes]
                label_path = destination / 'labels' / key / f'{frame}.json'
                label_path.write_text(json.dumps({'record': key, 'frame': frame,
                    'review_complete': True, 'ground_plane': (review.get('stats') or {}).get('ground_plane'),
                    'boxes': boxes}, indent=2, allow_nan=False) + '\n')
                entries.append({'id': f'{key}/{frame}', 'split': part, 'recording': record['name'],
                                'points': f'points/{key}/{frame}.bin',
                                'labels': f'labels/{key}/{frame}.json',
                                'revision': review.get('revision'), 'boxes': len(boxes)})
                if progress:
                    progress(len(entries), total)
    split_manifest = {part: [entry['id'] for entry in entries if entry['split'] == part]
                      for part in preview['split']}
    (destination / 'splits.json').write_text(json.dumps({'recordings': preview['split'],
        'frames': split_manifest, 'buffer_frames': buffer_frames}, indent=2) + '\n')
    exported_ids = set(split_manifest['train'])
    approved_exemplars = []
    audits = store.tree_audits() if hasattr(store, 'tree_audits') else {}
    for candidate, audit in audits.items():
        if audit.get('status') != 'approved':
            continue
        key, frame, box_id = audit.get('record'), audit.get('frame'), audit.get('box_id')
        if f'{key}/{frame}' not in exported_ids or key not in records:
            continue
        review = records[key]['completed'].get(frame)
        current = next((box for box in review['objects'] if box['id'] == box_id
                        and box['status'] == 'accepted' and box['class'] == 'Trees'), None) if review else None
        if current is None:
            continue
        # An audit of older geometry cannot silently approve a revised box.
        if any(current.get(field) != audit.get('box', {}).get(field)
               for field in ('center', 'dimensions', 'yaw')):
            continue
        transform = records[key]['sensor_to_processing']
        if transform is None:
            continue
        approved_exemplars.append({'candidate': candidate, 'source_record': key,
            'source_frame': frame, 'source_box_id': box_id, 'box': current,
            'points': f'points/{key}/{frame}.bin', 'sensor_to_processing': transform,
            'reviewer': audit.get('reviewer'), 'review_revision': review.get('revision'),
            'approved_at': audit.get('reviewed_at')})
    (destination / 'approved_tree_exemplars.json').write_text(json.dumps(
        {'policy': 'human-approved, current-geometry, training-split Trees only',
         'exemplars': approved_exemplars}, indent=2, allow_nan=False) + '\n')
    provenance = {key: {name: value for name, value in record.items()
                        if name not in ('root', 'frames', 'completed')}
                  for key, record in records.items()}
    manifest = {'format': '3dlod-lidar-training-v1', 'created_at': datetime.now(timezone.utc).isoformat(),
                'dataset': dataset, 'classes': list(classes), 'coordinate_frame': 'processing',
                'point_format': 'float32 little-endian XYZI', 'review_policy': 'completed reviewed boxes only',
                'augmentation_policy': 'none; augment training split only after individual exemplar approval',
                'preview': preview, 'recordings': provenance, 'frames': entries,
                'approved_tree_exemplar_count': len(approved_exemplars)}
    manifest_path = destination / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    return {'path': str(destination.resolve()), 'frames': len(entries),
            'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            'counts': preview['counts'], 'warnings': preview['warnings']}
