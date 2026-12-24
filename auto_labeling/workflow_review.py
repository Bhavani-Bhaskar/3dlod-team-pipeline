"""Paginated cross-recording queue for explicit frame review."""
import json


def review_queue(catalog, store, dataset, page=1, page_size=30):
    if type(page) is not int or page < 1 or type(page_size) is not int or not 1 <= page_size <= 100:
        raise ValueError('Invalid review queue page')
    if dataset not in catalog.dataset_names():
        raise ValueError('Dataset folder not found')
    claims = store.claims()
    rows = []
    for key in catalog._dataset_keys(dataset):
        if catalog.preparation_state(key)['state'] != 'ready':
            continue
        root = catalog.root(key)
        manifest = json.loads((root / 'manifest.json').read_text())
        progress = store.progress(key)
        saved = {review['frame']: review for review in store.snapshot(key)}
        for index, frame_data in enumerate(manifest.get('frames', [])):
            frame = str(frame_data['frame'])
            if progress.get(frame):
                continue
            record = saved.get(frame)
            if record is None:
                proposal = root / 'proposals' / f'{frame}.json'
                if not proposal.exists():
                    continue
                record = json.loads(proposal.read_text())
            boxes = record.get('objects', [])
            pending = [box for box in boxes if box.get('status') == 'pending']
            issues = []
            if record.get('review_complete'):
                issues.append('propagation awaiting review')
            if any('human_propagated' in box.get('flags', []) for box in pending):
                issues.append('carried box')
            if any(box.get('review_priority') == 'uncertain' for box in pending):
                issues.append('uncertain geometry')
            if any(box.get('class') == 'Trees' for box in pending):
                issues.append('tree proposal')
            if not boxes:
                issues.append('verify empty frame')
            if not issues:
                issues.append('pending proposals' if pending else 'finish review')
            priority = 0 if 'carried box' in issues or 'propagation awaiting review' in issues else \
                       1 if 'uncertain geometry' in issues else 2
            claim = claims.get(f'{key}:{frame}')
            rows.append({'record': key, 'recording': catalog.sources[key].name,
                         'frame': frame, 'index': index, 'pending_boxes': len(pending),
                         'issues': issues, 'claim': claim, 'priority': priority})
    rows.sort(key=lambda row: (row['priority'], row['recording'], row['index']))
    start = (page - 1) * page_size
    return {'dataset': dataset, 'total': len(rows), 'page': page, 'page_size': page_size,
            'pages': max(1, (len(rows) + page_size - 1) // page_size),
            'items': rows[start:start + page_size]}
