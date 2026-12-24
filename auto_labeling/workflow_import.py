"""Read-only historical label staging with exact source and timestamp checks."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


class LegacyImportIndex:
    def __init__(self, pedestrian_csv, tree_csv, safe_root):
        self.safe_root = Path(safe_root) if safe_root else None
        self.pedestrian_csv = Path(pedestrian_csv) if pedestrian_csv else None
        self.tree_csv = Path(tree_csv) if tree_csv else None
        self.pedestrians = {}
        self.trees = {}
        self.mappings = {}
        self.safe_keys = {}
        if self.pedestrian_csv and self.pedestrian_csv.is_file():
            with self.pedestrian_csv.open(newline='') as stream:
                for row in csv.DictReader(stream):
                    if row.get('label') != 'Pedestrian' or row.get('status') != 'accepted' \
                            or row.get('review_complete') != 'True':
                        continue
                    self.pedestrians.setdefault((row.get('recording_name'),
                        row.get('file_id'), str(row.get('frame_number'))), []).append(row)
        if self.tree_csv and self.tree_csv.is_file():
            with self.tree_csv.open(newline='') as stream:
                for row in csv.DictReader(stream):
                    if row.get('accepted') != 'True':
                        continue
                    candidate = row.get('candidate_id', '')
                    key = candidate.split('.', 1)[0]
                    self.trees.setdefault((key, str(row.get('frame', '')).zfill(6)), []).append(row)

    def _safe_key(self, catalog, key):
        if key in self.safe_keys:
            return self.safe_keys[key]
        if self.safe_root is None:
            return None
        source = catalog.sources[key]
        candidates = []
        for root in (self.safe_root / 'records').glob('*'):
            manifest_path, index_path = root / 'manifest.json', root / 'index.json'
            if not manifest_path.is_file() or not index_path.is_file():
                continue
            try:
                manifest = json.loads(manifest_path.read_text())
                index = json.loads(index_path.read_text())
            except (OSError, ValueError):
                continue
            if Path(str(manifest.get('source') or '')).name == source.name and \
                    (index.get('identity') or {}).get('size') == source.stat().st_size:
                candidates.append(root.name)
        result = candidates[0] if len(candidates) == 1 else None
        self.safe_keys[key] = result
        return result

    def _mapping(self, catalog, key):
        if key in self.mappings:
            return self.mappings[key]
        mapping = {}
        old_key = self._safe_key(catalog, key)
        if old_key is None:
            self.mappings[key] = mapping
            return mapping
        old_root = self.safe_root / 'records' / old_key
        old_index_path = old_root / 'index.json'
        current_root = catalog.root(key)
        current_index_path = current_root / 'index.json'
        current_manifest_path = current_root / 'manifest.json'
        if not all(path.is_file() for path in (old_index_path, current_index_path, current_manifest_path)):
            self.mappings[key] = mapping
            return mapping
        old = json.loads(old_index_path.read_text())
        current = json.loads(current_index_path.read_text())
        current_manifest = json.loads(current_manifest_path.read_text())
        identity = old.get('identity') or {}
        if identity.get('size') != catalog.sources[key].stat().st_size:
            self.mappings[key] = mapping
            return mapping
        old_transform = (identity.get('config') or {}).get('sensor_to_processing')
        new_transform = (current_manifest.get('config') or {}).get('sensor_to_processing')
        if old_transform is None or new_transform is None or not np.allclose(old_transform, new_transform):
            self.mappings[key] = mapping
            return mapping
        old_times = {}
        for index, entry in enumerate(old.get('cloud') or []):
            stamp = entry.get('log_ns')
            if stamp is not None:
                old_times.setdefault(int(stamp), []).append(f'{index:06d}')
        for entry in current.get('frames') or current.get('cloud') or []:
            stamp = entry.get('log_time_ns', entry.get('log_ns'))
            frame = str(entry.get('frame', entry.get('ordinal', 0))).zfill(6)
            if stamp is not None and len(old_times.get(int(stamp), [])) == 1:
                mapping[frame] = old_times[int(stamp)][0]
        self.mappings[key] = mapping
        return mapping

    @staticmethod
    def _geometry(row):
        return {'center': [float(row[f'center_{axis}']) for axis in 'xyz'],
                'dimensions': [float(row[name]) for name in ('length', 'width', 'height')],
                'yaw': float(row['yaw_radians'])}

    def frame(self, catalog, key, frame):
        frame = str(frame).zfill(6)
        source = catalog.sources[key]
        current_name = source.name
        suggestions = []
        old_frame = self._mapping(catalog, key).get(frame)
        if old_frame and self.safe_root:
            old_key = self._safe_key(catalog, key)
            old_root = self.safe_root / 'records' / old_key
            old_review_path = old_root / 'reviews' / f'{old_frame}.json'
            if old_review_path.is_file():
                old_review = json.loads(old_review_path.read_text())
                if old_review.get('review_complete') is True:
                    approved = {box['id']: box for box in old_review.get('objects', [])
                                if box.get('status') == 'accepted' and box.get('class') == 'Pedestrian'}
                    rows = self.pedestrians.get((current_name, old_key, str(int(old_frame))), [])
                    for row in rows:
                        original = approved.get(row.get('box_id'))
                        if original is None:
                            continue
                        geometry = self._geometry(row)
                        if any(not np.allclose(geometry[field], original[field], atol=1e-4)
                               for field in ('center', 'dimensions', 'yaw')):
                            continue
                        suggestions.append({'id': f'legacy-ped-{old_key}-{old_frame}-{row["box_id"]}',
                            'class': 'Pedestrian', 'status': 'pending', **geometry,
                            'propagate_to_next': False,
                            'flags': ['historical_approved_pedestrian', 'requires_current_frame_review'],
                            'import_provenance': {'source': str(self.pedestrian_csv),
                                'source_record': old_key, 'source_frame': old_frame,
                                'source_box_id': row['box_id'], 'source_revision': row.get('revision'),
                                'log_timestamp_match': True, 'transform_match': True}})
        for row in self.trees.get((key, frame), []):
            if row.get('recording') != current_name:
                continue
            if row.get('dataset') != catalog.dataset_for(key):
                source_folder = Path(catalog.directory).parent / str(row.get('dataset', ''))
                original_source = source_folder / current_name
                if not original_source.is_file():
                    continue
                original_stat, current_stat = original_source.stat(), source.stat()
                if (original_stat.st_size, original_stat.st_mtime_ns) != (current_stat.st_size, current_stat.st_mtime_ns):
                    continue
            geometry = self._geometry(row)
            candidate = row['candidate_id']
            suggestions.append({'id': f'candidate-tree-{candidate}', 'class': 'Trees',
                'status': 'pending', **geometry, 'propagate_to_next': False,
                'flags': ['automatic_tree_filter_pass', 'requires_human_review'],
                'import_provenance': {'source': str(self.tree_csv),
                    'candidate_id': candidate, 'filter_passed': True,
                    'human_approved': False, 'source_record': key, 'source_frame': frame}})
        return suggestions
