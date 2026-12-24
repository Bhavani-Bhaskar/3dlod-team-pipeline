"""Local-only review server, atomic annotation saves, verified-only export."""
import copy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlparse
import numpy as np
from .__main__ import write_json


def set_default_class(root, name='Pedestrian'):
    """Apply the requested default to untouched proposals, preserving saved reviews."""
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    if name not in manifest['config']['classes']:
        raise ValueError('Choose a class present in the run configuration')
    changed = 0
    for frame in manifest['frames']:
        path = root/'proposals'/f'{frame["frame"]}.json'
        proposal = json.loads(path.read_text())
        for box in proposal['objects']:
            if box['status'] == 'pending' and box['class'] == 'unknown':
                box['class'] = name
                box['class_source'] = 'user_requested_default'
                changed += 1
        write_json(path, proposal)
    manifest['config']['default_class'] = name
    manifest['default_class_note'] = 'User requested default; saved human reviews are unchanged'
    write_json(root/'manifest.json', manifest)
    print(f'Defaulted {changed} untouched proposals to {name}; saved reviews preserved')


def reviewed_frames(root, manifest):
    selected = []
    for frame in manifest['frames']:
        stem = frame['frame']
        path = root/'reviews'/f'{stem}.json'
        if not path.exists():
            continue
        proposal = json.loads((root/'proposals'/f'{stem}.json').read_text())
        from .lazy import excluded
        if excluded(proposal.get('source_mcap',manifest.get('source',''))):
            continue
        review = validate_review(json.loads(path.read_text()), proposal, manifest['config']['classes'])
        if review['review_complete']:
            selected.append(review)
    if not selected:
        raise ValueError('No fully reviewed frames; validate frames in the reviewer before export')
    return selected


def validate_review(review, proposal, classes):
    if review.get('frame') != proposal['frame'] or not isinstance(review.get('objects'), list):
        raise ValueError('Invalid frame or objects')
    if type(review.get('review_complete')) is not bool:
        raise ValueError('review_complete must be a boolean')
    ids = set()
    for box in review['objects']:
        if not isinstance(box,dict):
            raise ValueError('Each box must be an object')
        if not isinstance(box.get('id'), str) or not box['id'] or box['id'] in ids:
            raise ValueError('Box IDs must be unique')
        ids.add(box['id'])
        for key in ['center', 'dimensions']:
            value = np.asarray(box.get(key), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f'Invalid {key}')
        if np.any(np.asarray(box['dimensions'], dtype=float) <= 0) or not np.isfinite(float(box.get('yaw', float('nan')))):
            raise ValueError('Dimensions must be positive and yaw finite')
        if box.get('status') not in ['pending', 'accepted', 'rejected', 'deleted']:
            raise ValueError('Invalid review status')
        if box.get('class') not in ['unknown'] + classes:
            raise ValueError('Invalid class')
        if 'propagate_to_next' in box and type(box['propagate_to_next']) is not bool:
            raise TypeError('propagate_to_next must be a boolean')
        if box['status'] == 'accepted' and box['class'] == 'unknown':
            raise ValueError('Assign a class before accepting a box')
        if review['review_complete'] and box['status'] == 'pending':
            raise ValueError('Review every box before completing the frame')
    if not {b['id'] for b in proposal['objects']} <= ids:
        raise ValueError('Keep original proposals; mark unwanted boxes deleted or rejected')
    result = copy.deepcopy(proposal)
    result.update(objects=review['objects'], review_complete=review['review_complete'],
                  reviewed_at=datetime.now(timezone.utc).isoformat())
    return result


def export_verified(root, destination):
    root, destination = Path(root), Path(destination)
    manifest = json.loads((root/'manifest.json').read_text())
    selected = reviewed_frames(root, manifest)
    destination.mkdir(parents=True, exist_ok=False)
    for sub in ['points','labels']:
        (destination/sub).mkdir()
    for review in selected:
        stem = review['frame']
        shutil.copy2(root/'points'/f'{stem}.npz', destination/'points'/f'{stem}.npz')
        review['objects'] = [b for b in review['objects'] if b['status'] == 'accepted']
        write_json(destination/'labels'/f'{stem}.json', review)
    write_json(destination/'dataset.json', dict(format='3DLOD-reviewed-v1', source=manifest['source'],
               conventions=manifest['conventions'], config=manifest['config'], frames=[r['frame'] for r in selected],
               split='unassigned; split by recording before training'))
    print(f'Exported {len(selected)} verified frames to {destination}')


def serve(root, port):
    root = Path(root).resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    allowed = {f['frame'] for f in manifest['frames']}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, content_type='application/json', status=200):
            if not isinstance(data, bytes):
                data = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == '/':
                return self.reply(Path(__file__).with_name('review.html').read_bytes(), 'text/html; charset=utf-8')
            if path == '/api/manifest':
                data = copy.deepcopy(manifest)
                for frame in data['frames']:
                    saved = root/'reviews'/f'{frame["frame"]}.json'
                    frame['review_complete'] = saved.exists() and json.loads(saved.read_text())['review_complete']
                return self.reply(data)
            match = re.fullmatch(r'/api/(frame|points)/(\d{6})', path)
            if not match or match[2] not in allowed:
                return self.reply({'error':'Not found'}, status=404)
            stem = match[2]
            if match[1] == 'frame':
                saved = root/'reviews'/f'{stem}.json'
                path = saved if saved.exists() else root/'proposals'/f'{stem}.json'
                return self.reply(json.loads(path.read_text()))
            with np.load(root/'points'/f'{stem}.npz') as data:
                # All retained XYZ points are available for review, not only clustered points.
                xyz = data['points'][:, :3].astype('<f4')
            return self.reply(xyz.tobytes(), 'application/octet-stream')

        def do_POST(self):
            try:
                origin = self.headers.get('Origin')
                if origin and origin != f'http://{self.headers.get("Host")}':
                    return self.reply({'error':'Cross-origin saves are not allowed'}, status=403)
                if self.headers.get('Content-Type') != 'application/json':
                    return self.reply({'error':'Use application/json'}, status=415)
                match = re.fullmatch(r'/api/frame/(\d{6})', urlparse(self.path).path)
                if not match or match[1] not in allowed:
                    return self.reply({'error':'Not found'}, status=404)
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 5_000_000:
                    raise ValueError('Invalid request size')
                data = json.loads(self.rfile.read(size))
                proposal = json.loads((root/'proposals'/f'{match[1]}.json').read_text())
                result = validate_review(data, proposal, manifest['config']['classes'])
                write_json(root/'reviews'/f'{match[1]}.json', result)
                self.reply({'saved':True, 'review_complete':result['review_complete']})
            except (ValueError, TypeError, KeyError) as error:
                self.reply({'error':str(error)}, status=400)

    print(f'Review {len(allowed)} frames at http://127.0.0.1:{port}', flush=True)
    HTTPServer(('127.0.0.1', port), Handler).serve_forever()
