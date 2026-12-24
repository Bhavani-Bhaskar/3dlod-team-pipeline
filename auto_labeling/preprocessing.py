"""Prepare new MCAP recordings as synchronized KITTI-style review inputs."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import time

import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from .__main__ import write_json
from .geometry import propose
from .kitti import calibration_text, image_png, label_line
from .mcap_io import pointcloud_array
from .poses import PoseBuffer


ROLE_SCHEMAS = {
    'lidar': 'sensor_msgs/msg/PointCloud2',
    'image': 'sensor_msgs/msg/Image',
    'camera_info': 'sensor_msgs/msg/CameraInfo',
    'tf': 'tf2_msgs/msg/TFMessage',
    'tf_static': 'tf2_msgs/msg/TFMessage',
}


def schema_name(name):
    name = name or ''
    if not name or '/msg/' in name:
        return name
    namespace, separator, message = name.rpartition('/')
    return f'{namespace}/msg/{message}' if separator else name


def source_identity(source):
    source = Path(source)
    stat = source.stat()
    return {'name': source.name, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def recording_key(path):
    """Stable per filename so a changed file cannot silently duplicate reviewed data."""
    return hashlib.sha256(Path(path).name.encode()).hexdigest()[:16]


def topic_inventory(source):
    """Read only the MCAP summary/footer; do not decode any sensor messages."""
    source = Path(source)
    with source.open('rb') as stream:
        summary = make_reader(stream).get_summary()
    if summary is None:
        raise ValueError('MCAP has no readable summary; repair/reindex it before importing')
    counts = summary.statistics.channel_message_counts if summary.statistics else {}
    result = []
    for channel_id, channel in sorted(summary.channels.items()):
        schema = summary.schemas.get(channel.schema_id)
        result.append({
            'topic': channel.topic,
            'schema': schema_name(schema.name if schema else None),
            'encoding': channel.message_encoding,
            'messages': int(counts.get(channel_id, 0)),
        })
    return result


def validate_selection(inventory, selection):
    if not isinstance(selection, dict):
        raise ValueError('Topic selection must be an object')
    by_topic = {item['topic']: item for item in inventory}
    cleaned = {}
    for role, expected in ROLE_SCHEMAS.items():
        topic = selection.get(role)
        if role == 'lidar' and (not isinstance(topic, str) or not topic):
            raise ValueError(f'Select a {role.replace("_", " ")} topic')
        if topic in (None, ''):
            continue
        if not isinstance(topic, str):
            raise ValueError(f'Invalid {role.replace("_", " ")} topic')
        item = by_topic.get(topic)
        if item is None:
            raise ValueError(f'Topic {topic} is not present in this MCAP')
        if item['encoding'] != 'cdr':
            raise ValueError(f'Topic {topic} is not ROS 2 CDR encoded')
        if item['schema'] != expected:
            raise ValueError(f'{topic} is {item["schema"] or "untyped"}, expected {expected}')
        cleaned[role] = topic
    distinct = [topic for topic in (cleaned.get('lidar'), cleaned.get('image'), cleaned.get('camera_info')) if topic]
    if len(distinct) != len(set(distinct)):
        raise ValueError('LiDAR, image and CameraInfo must be different topics')
    if cleaned.get('tf') and cleaned.get('tf_static') and cleaned['tf'] == cleaned['tf_static']:
        raise ValueError('Dynamic TF and static TF must be different topics')
    return cleaned


def header_stamp(data, fallback):
    """PointCloud2, Image and CameraInfo all begin with a ROS 2 Header."""
    if len(data) < 12 or data[:2] not in (b'\x00\x00', b'\x00\x01'):
        raise ValueError('Expected ROS 2 CDR v1 encoding with a leading Header')
    sec, nsec = struct.unpack_from('<iI' if data[1] == 1 else '>iI', data, 4)
    if nsec >= 10**9:
        raise ValueError('Invalid ROS timestamp')
    return sec * 10**9 + nsec or fallback


def nearest(entries, stamp, tolerance_ns):
    import bisect
    if not entries:
        return None
    stamps = [entry['stamp_ns'] for entry in entries]
    index = bisect.bisect_left(stamps, stamp)
    candidates = [entries[i] for i in (index - 1, index) if 0 <= i < len(entries)]
    best = min(candidates, key=lambda entry: abs(entry['stamp_ns'] - stamp))
    return best if abs(best['stamp_ns'] - stamp) <= tolerance_ns else None


def _message_index(source, topics):
    selected = {topics['lidar']: 'lidar'}
    for role in ('image', 'camera_info'):
        if topics.get(role):
            selected[topics[role]] = role
    streams = {role: [] for role in selected.values()}
    last, duplicate = {}, {}
    with Path(source).open('rb') as stream:
        for schema, channel, message in make_reader(stream).iter_messages(topics=list(selected)):
            role = selected[channel.topic]
            if schema is None or schema_name(schema.name) != ROLE_SCHEMAS[role]:
                raise ValueError(f'Unexpected schema while reading {channel.topic}')
            ordinal = duplicate.get(channel.topic, 0) + 1 if last.get(channel.topic) == message.log_time else 0
            duplicate[channel.topic] = ordinal
            last[channel.topic] = message.log_time
            streams[role].append({
                'log_ns': message.log_time,
                'stamp_ns': header_stamp(message.data, message.log_time),
                'ordinal': ordinal,
                'source_index': len(streams[role]),
            })
    for role in streams:
        streams[role].sort(key=lambda entry: entry['stamp_ns'])
    if not streams['lidar']:
        raise ValueError(f'No LiDAR messages found on {topics["lidar"]}')
    return streams


def _xyzi(points):
    result = np.zeros((len(points), 4), dtype='<f4')
    result[:, :3] = points[:, :3]
    if points.shape[1] > 3:
        result[:, 3] = np.nan_to_num(points[:, 3], nan=0, posinf=0, neginf=0)
    return result


def _prepare_one(stage, source, request, stem, cfg, poses, detector=None):
    cloud = request['messages']['lidar']
    image = request['messages'].get('image')
    info = request['messages'].get('camera_info')
    stamp = request['lidar_entry']['stamp_ns']
    projection = rectification = processing_to_camera = overlay_transform = None
    camera_reason = 'No image topic selected'
    if image is not None and info is not None:
        if image.header.frame_id != info.header.frame_id or (image.width, image.height) != (info.width, info.height):
            return None, 'image_camera_info_mismatch'
        if poses is not None:
            poses.world = info.header.frame_id.lstrip('/')
            sensor_to_camera = poses.lookup(cloud.header.frame_id, stamp)
        else:
            sensor_to_camera = None
        if sensor_to_camera is not None:
            projection = np.asarray(info.p, dtype=float).reshape(3, 4)
            rectification = np.asarray(info.r, dtype=float).reshape(3, 3)
            if not np.isfinite(projection).all() or abs(np.linalg.det(projection[:, :3])) < 1e-9:
                return None, 'invalid_camera_projection'
            processing_to_sensor = np.linalg.inv(np.asarray(cfg['sensor_to_processing'], dtype=float))
            processing_to_camera = sensor_to_camera @ processing_to_sensor
            rectified = np.eye(4)
            rectified[:3, :3] = rectification
            overlay_transform = rectified @ processing_to_camera
            camera_reason = None
        else:
            camera_reason = 'No LiDAR-to-camera transform available'
    elif image is not None:
        camera_reason = 'No matching CameraInfo topic available'

    raw, names = pointcloud_array(cloud)
    points, boxes, stats = propose(raw, cfg)
    from .lazy import triage
    for box in boxes:
        triage(box, stats['ground_plane'])
        box['flags'].append('semantic_class_unverified')
    boxes.sort(key=lambda box: box['review_priority'] == 'uncertain')

    if overlay_transform is not None:
        for box in boxes:
            try:
                line, metadata = label_line(box, overlay_transform, projection, (image.width, image.height))
                box['image_bbox'] = list(map(float, line.split()[4:8])) if metadata['image_visible'] else None
            except ValueError:
                box['image_bbox'] = None

    point_path = stage / 'training' / 'velodyne' / f'{stem}.bin'
    image_path = stage / 'training' / 'image_2' / f'{stem}.png'
    calib_path = stage / 'training' / 'calib' / f'{stem}.txt'
    label_path = stage / 'training' / 'label_2' / f'{stem}.txt'
    _xyzi(points).tofile(point_path)
    if image is not None:
        image_path.write_bytes(image_png(image))
    if overlay_transform is not None:
        calib_path.write_text(calibration_text(projection, rectification, processing_to_camera))
    else:
        calib_path.write_text('')
    label_path.write_text('')
    camera = {'available': image is not None, 'overlay_available': overlay_transform is not None}
    if image is not None:
        camera.update(stamp_ns=request['image_entry']['stamp_ns'],
                      delta_ms=(request['image_entry']['stamp_ns'] - stamp) / 1e6,
                      size=[image.width, image.height])
    if projection is not None:
        camera['projection'] = projection.tolist()
    if overlay_transform is not None:
        camera['transform'] = overlay_transform.tolist()
    if camera_reason:
        camera['reason'] = camera_reason
    if detector is not None and image is not None:
        detections = detector(image_path)
        camera['detections'] = detections
        from .vision import attach_evidence
        attach_evidence(boxes, detections)
    result = {
        'frame': stem,
        'source_index': request['source_index'],
        'source_mcap': str(Path(source).resolve()),
        'sensor_frame': cloud.header.frame_id,
        'log_time_ns': request['lidar_entry']['log_ns'],
        'sensor_time_ns': stamp,
        'fields': names,
        'stats': stats,
        'objects': boxes,
        'review_complete': False,
        'camera': camera,
        'tracking_note': 'Prepared sequentially from synchronized MCAP sensor topics',
    }
    write_json(stage / 'proposals' / f'{stem}.json', result)
    metadata = {
        'frame': stem,
        'source_index': request['source_index'],
        'lidar_stamp_ns': stamp,
    }
    if image is not None:
        metadata.update(image_stamp_ns=request['image_entry']['stamp_ns'],
                        image_delta_ms=camera['delta_ms'])
    write_json(stage / 'review_metadata' / f'{stem}.json', metadata)
    return result, None


def prepare_recording(root, source, cfg, topics, detector=None):
    """Create one immutable prepared dataset. Existing completed data is never overwritten."""
    root, source = Path(root), Path(source)
    root.mkdir(parents=True, exist_ok=True)
    inventory = topic_inventory(source)
    topics = validate_selection(inventory, topics)
    identity = source_identity(source)
    selection_path = root / 'topic_selection.json'
    selected = json.loads(selection_path.read_text()) if selection_path.exists() else None
    if selected and (selected.get('identity') != identity or selected.get('topics') != topics):
        raise ValueError('Source or selected topics changed; existing review data was not overwritten')
    manifest_path = root / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('version', 0) >= 3 and manifest.get('source_identity') == identity and manifest.get('topics') == topics and manifest.get('state') == 'complete':
            return manifest
        if manifest.get('frames'):
            raise ValueError('This recording already contains prepared or reviewed frames; use a new filename/cache to preserve them')

    # A process can be killed during final promotion. Until manifest.json is
    # promoted last, these are only generated, unreachable inputs and are safe
    # to rebuild. Review files and the SQLite database are never touched here.
    for name in ('training', 'ImageSets', 'proposals', 'review_metadata', 'index.json'):
        partial = root / name
        if partial.is_dir():shutil.rmtree(partial)
        elif partial.exists():partial.unlink()

    stage = root / '.preparing-kitti'
    if stage.exists():
        shutil.rmtree(stage)
    for sub in ('training/velodyne', 'training/image_2', 'training/calib', 'training/label_2',
                'ImageSets', 'proposals', 'review_metadata'):
        (stage / sub).mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    status = {'state': 'indexing', 'identity': identity, 'topics': topics, 'processed': 0, 'skipped': 0}
    write_json(root / 'preparation_status.json', status)
    try:
        streams = _message_index(source, topics)
        tolerance_ns = int(float(cfg.get('max_image_delta_ms', 100)) * 1e6)
        requests, skipped = [], defaultdict(int)
        for lidar_entry in streams['lidar']:
            request = {'source_index': lidar_entry['source_index'], 'lidar_entry': lidar_entry, 'messages': {}}
            if topics.get('image'):
                image_entry = nearest(streams.get('image', []), lidar_entry['stamp_ns'], tolerance_ns)
                if image_entry is None:
                    skipped['missing_image'] += 1
                    continue
                request['image_entry'] = image_entry
                if topics.get('camera_info'):
                    info_entry = nearest(streams.get('camera_info', []), image_entry['stamp_ns'], tolerance_ns)
                    if info_entry is None:
                        skipped['missing_camera_info'] += 1
                        continue
                    request['camera_info_entry'] = info_entry
            request['messages'] = {}
            requests.append(request)
        if not requests:
            raise ValueError('No LiDAR frames are available with the selected topics')
        status.update(state='processing', eligible=len(requests), lidar_messages=len(streams['lidar']), skipped=sum(skipped.values()), skip_reasons=dict(skipped))
        write_json(root / 'preparation_status.json', status)

        poses = None
        if topics.get('tf') and topics.get('tf_static'):
            poses = PoseBuffer(source, tf_topic=topics['tf'], tf_static_topic=topics['tf_static'])
        role_topic = {role: topics[role] for role in ('lidar', 'image', 'camera_info') if topics.get(role)}
        topic_role = {topic: role for role, topic in role_topic.items()}
        targets = {role: defaultdict(list) for role in role_topic}
        entry_name = {'lidar': 'lidar_entry', 'image': 'image_entry', 'camera_info': 'camera_info_entry'}
        for request_index, request in enumerate(requests):
            for role in role_topic:
                entry = request[entry_name[role]]
                targets[role][(entry['log_ns'], entry['ordinal'])].append(request_index)
        last, duplicate, cursor, output_count = {}, {}, 0, 0
        manifest_frames = []
        with source.open('rb') as stream:
            messages = make_reader(stream, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=list(topic_role))
            for schema, channel, record, message in messages:
                role = topic_role[channel.topic]
                ordinal = duplicate.get(channel.topic, 0) + 1 if last.get(channel.topic) == record.log_time else 0
                duplicate[channel.topic] = ordinal
                last[channel.topic] = record.log_time
                for request_index in targets[role].get((record.log_time, ordinal), ()):
                    requests[request_index]['messages'][role] = message
                required_roles = set(role_topic)
                while cursor < len(requests) and set(requests[cursor]['messages']) == required_roles:
                    stem = f'{output_count:06d}'
                    prepared, reason = _prepare_one(stage, source, requests[cursor], stem, cfg, poses, detector)
                    requests[cursor]['messages'].clear()
                    cursor += 1
                    if reason:
                        skipped[reason] += 1
                    else:
                        manifest_frames.append({key: prepared[key] for key in ('frame', 'source_index', 'log_time_ns', 'sensor_time_ns')})
                        output_count += 1
                    if cursor % 20 == 0 or cursor == len(requests):
                        status.update(processed=output_count, examined=cursor, skipped=sum(skipped.values()), skip_reasons=dict(skipped))
                        write_json(root / 'preparation_status.json', status)
        if cursor != len(requests):
            raise ValueError(f'MCAP ended before {len(requests) - cursor} indexed sensor groups could be decoded')
        if not manifest_frames:
            raise ValueError('All synchronized frames were skipped; check image calibration and LiDAR-camera TF')

        ids = ''.join(frame['frame'] + '\n' for frame in manifest_frames)
        for name in ('train', 'trainval'):
            (stage / 'ImageSets' / f'{name}.txt').write_text(ids)
        for name in ('val', 'test'):
            (stage / 'ImageSets' / f'{name}.txt').write_text('')
        manifest = {
            'version': 3,
            'format': 'KITTI-style',
            'state': 'complete',
            'source': str(source.resolve()),
            'source_identity': identity,
            'topics': topics,
            'config': cfg,
            'frames': manifest_frames,
            'skipped_frames': sum(skipped.values()),
            'skip_reasons': dict(skipped),
            'processing_seconds': round(time.monotonic() - started, 3),
            'conventions': {'coordinates': 'processing frame, meters, right handed, +Z up',
                            'center': 'geometric center', 'dimensions': 'length,width,height',
                            'yaw': 'radians around +Z'},
        }
        write_json(stage / 'manifest.json', manifest)
        write_json(stage / 'index.json', {'identity': identity, 'topics': topics, 'frames': manifest_frames})
        # manifest.json is the readiness marker and is promoted last.
        promoted = ('training', 'ImageSets', 'proposals', 'review_metadata', 'index.json', 'manifest.json')
        collisions = [str(root / name) for name in promoted if (root / name).exists()]
        if collisions:
            raise ValueError('Prepared destinations already exist and were not overwritten: ' + ', '.join(collisions))
        for name in promoted:
            destination = root / name
            os.replace(stage / name, destination)
        stage.rmdir()
        status.update(state='ready', processed=len(manifest_frames), examined=len(requests),
                      skipped=sum(skipped.values()), skip_reasons=dict(skipped),
                      processing_seconds=manifest['processing_seconds'])
        write_json(root / 'preparation_status.json', status)
        return manifest
    except Exception as error:
        status.update(state='failed', error=str(error), processing_seconds=round(time.monotonic() - started, 3))
        write_json(root / 'preparation_status.json', status)
        raise
