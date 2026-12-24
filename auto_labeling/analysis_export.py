"""Build one pandas-ready row per reviewed 3D box without changing reviews."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

import numpy as np

from .geometry import count_points_in_box
from .storage import load_points


COLUMNS = [
    'file_id', 'recording_name', 'recording_path', 'frame_number', 'frame_id',
    'box_number', 'box_id', 'label', 'status', 'review_complete', 'reviewer',
    'revision', 'length', 'width', 'height', 'center_x', 'center_y',
    'center_z', 'yaw_radians', 'num_points',
]


def _record_metadata(root: Path):
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    source = manifest.get('source', '')
    return source, Path(source).name if source else root.name


def export_box_dataset(cache, destination, progress=None):
    """Export accepted boxes from completed reviews to one pandas-ready CSV.

    Point counts use the actual retained point cloud and exclude only the thin
    fitted-ground band. The SQLite database and all output records are opened
    read-only and are never materialized or rewritten by this operation.
    """
    cache = Path(cache)
    destination = Path(destination)
    if destination.suffix.lower() != '.csv':
        destination = destination / 'box_dataset.csv'
    destination.parent.mkdir(parents=True, exist_ok=True)
    database = cache / 'team.sqlite3'
    if not database.exists():
        raise FileNotFoundError(f'Review database not found: {database}')

    connection = sqlite3.connect(f'file:{database.resolve()}?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    try:
        reviews = list(connection.execute(
            'SELECT record,frame,revision,data FROM reviews ORDER BY record,frame'))
    finally:
        connection.close()

    records = {}
    rows_written = 0
    with NamedTemporaryFile('w', encoding='utf-8', newline='',
                            dir=destination.parent, prefix=destination.name+'.',
                            suffix='.tmp', delete=False) as temporary:
        temporary_path = Path(temporary.name)
        writer = csv.DictWriter(temporary, fieldnames=COLUMNS)
        writer.writeheader()
        try:
            for review_number, row in enumerate(reviews, 1):
                record_id, frame_id = row['record'], row['frame']
                root = cache / 'records' / record_id
                if record_id not in records:
                    source, name = _record_metadata(root)
                    records[record_id] = (source, name)
                source, recording_name = records[record_id]
                review = json.loads(row['data'])
                cloud = np.empty((0, 3), dtype=float)
                try:cloud = np.asarray(load_points(root,frame_id))[:, :3]
                except FileNotFoundError:pass
                plane = (review.get('stats') or {}).get('ground_plane')
                if plane is None:
                    proposal_path = root / 'proposals' / f'{frame_id}.json'
                    if proposal_path.exists():
                        plane = (json.loads(proposal_path.read_text()).get('stats') or {}).get('ground_plane')
                if not review.get('review_complete'):
                    continue
                accepted=[box for box in review.get('objects', []) if box.get('status')=='accepted']
                for box_number, box in enumerate(accepted, 1):
                    dimensions = list(box.get('dimensions') or ['', '', ''])
                    center = list(box.get('center') or ['', '', ''])
                    point_count = count_points_in_box(cloud, box, plane) if len(cloud) else 0
                    writer.writerow({
                        'file_id': record_id,
                        'recording_name': recording_name,
                        'recording_path': source,
                        'frame_number': int(frame_id),
                        'frame_id': frame_id,
                        'box_number': box_number,
                        'box_id': box.get('id', ''),
                        'label': box.get('class', ''),
                        'status': box.get('status', ''),
                        'review_complete': bool(review.get('review_complete')),
                        'reviewer': review.get('reviewer', ''),
                        'revision': row['revision'],
                        'length': dimensions[0], 'width': dimensions[1], 'height': dimensions[2],
                        'center_x': center[0], 'center_y': center[1], 'center_z': center[2],
                        'yaw_radians': box.get('yaw', ''),
                        'num_points': point_count,
                    })
                    rows_written += 1
                if progress and (review_number % 250 == 0 or review_number == len(reviews)):
                    progress(review_number, len(reviews), rows_written)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
    temporary_path.replace(destination)
    return {'path': str(destination), 'reviews': len(reviews),
            'boxes': rows_written, 'recordings': len(records)}
