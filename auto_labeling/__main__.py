import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .mcap_io import inspect_mcap, frames
from .geometry import propose
from .tracking import Tracker


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate_config(cfg):
    if cfg.get('default_class', 'Pedestrian') not in cfg['classes']:
        raise ValueError('default_class must be included in classes')
    t = np.asarray(cfg['sensor_to_processing'], dtype=float)
    if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0,0,0,1]):
        raise ValueError('sensor_to_processing must be a finite rigid 4x4 transform')
    if not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(t[:3,:3]), 1):
        raise ValueError('sensor_to_processing rotation must be right handed and orthonormal')
    for low, high in [('roi_min','roi_max'), ('ego_min','ego_max')]:
        if cfg[low] is None and cfg[high] is None and low == 'ego_min':
            continue
        a, b = np.asarray(cfg[low], dtype=float), np.asarray(cfg[high], dtype=float)
        if a.shape != (3,) or b.shape != (3,) or not np.isfinite([a,b]).all() or not np.all(a < b):
            raise ValueError(f'Invalid {low}/{high}')
    if cfg['voxel_size'] <= 0 or cfg['min_range'] < 0 or cfg['max_range'] <= cfg['min_range']:
        raise ValueError('Invalid voxel size or range')


def process(args):
    from .lazy import excluded
    if excluded(args.mcap):
        raise ValueError('_10_filtered.mcap is excluded from this dataset')
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    if args.stride < 1 or args.start < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError('Invalid start, stride or limit')
    info = inspect_mcap(args.mcap)
    topics = sorted({c['topic'] for c in info['channels'] if c['schema'] and c['schema'].replace('/msg/','/') == 'sensor_msgs/PointCloud2'})
    topic = args.topic
    if topic is None:
        if len(topics) != 1:
            raise ValueError(f'Select --topic from {topics}')
        topic = topics[0]
    if topic not in topics:
        raise ValueError(f'PointCloud2 topic {topic} not found; available: {topics}')
    if args.output.exists():
        raise FileExistsError('Choose a new output directory; existing proposals/reviews will not be overwritten')
    args.output.mkdir(parents=True)
    for sub in ['points', 'proposals', 'reviews']:
        (args.output/sub).mkdir()
    manifest = dict(version=1, source=str(args.mcap.resolve()), source_size=args.mcap.stat().st_size,
                    source_mtime_ns=args.mcap.stat().st_mtime_ns, topic=topic, config=cfg,
                    config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                    conventions={'coordinates':'processing frame, meters, right handed, +Z up',
                                 'center':'geometric center', 'dimensions':'length,width,height',
                                 'yaw':'radians counterclockwise about +Z; length axis, not semantic heading'},
                    state='processing', frames=[], inspection=info)
    write_json(args.output/'manifest.json', manifest)
    tracker = Tracker(cfg['tracking'])
    from .poses import PoseBuffer
    poses = PoseBuffer(args.mcap, cfg['tracking'].get('world_frame', 'odom'))
    started = time.monotonic()
    try:
        for index, (points, meta) in enumerate(frames(args.mcap, topic)):
            if index < args.start or (index-args.start) % args.stride:
                continue
            stem = f'{index:06d}'
            p, boxes, stats = propose(points, cfg)
            stamp = meta['sensor_time_ns'] or meta['log_time_ns']
            sensor_to_world = poses.lookup(meta['sensor_frame'], stamp)
            processing_to_world = None if sensor_to_world is None else sensor_to_world @ np.linalg.inv(np.asarray(cfg['sensor_to_processing']))
            tracker.update(boxes, stamp, processing_to_world)
            meta['pose_available'] = processing_to_world is not None
            meta['processing_to_world'] = None if processing_to_world is None else processing_to_world.tolist()
            if not cfg['calibration_confirmed']:
                for box in boxes:
                    box['flags'].append('calibration_unconfirmed')
            np.savez_compressed(args.output/'points'/f'{stem}.npz', points=p)
            record = dict(frame=stem, source_index=index, **meta, stats=stats, objects=boxes,
                          review_complete=False)
            write_json(args.output/'proposals'/f'{stem}.json', record)
            manifest['frames'].append({'frame':stem, 'source_index':index, **meta, 'stats':stats})
            write_json(args.output/'manifest.json', manifest)
            print(f'{stem}: {stats["retained_points"]} points, {len(boxes)} proposals', flush=True)
            if args.limit is not None and len(manifest['frames']) >= args.limit:
                break
        if not manifest['frames']:
            raise ValueError('No frames selected')
        manifest['state'] = 'complete'
    except Exception as error:
        manifest['state'], manifest['error'] = 'failed', str(error)
        raise
    finally:
        manifest['processing_seconds'] = round(time.monotonic()-started, 2)
        write_json(args.output/'manifest.json', manifest)


def main():
    parser = argparse.ArgumentParser(description='MCAP to reviewable 3D object proposals')
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect')
    inspect.add_argument('mcap', type=Path)
    run = commands.add_parser('run')
    run.add_argument('mcap', type=Path)
    run.add_argument('--topic')
    run.add_argument('--config', type=Path, default=Path(__file__).resolve().parent.parent/'configs/default.json')
    run.add_argument('--output', required=True, type=Path)
    run.add_argument('--start', type=int, default=0)
    run.add_argument('--stride', type=int, default=1)
    run.add_argument('--limit', type=int)
    batch = commands.add_parser('run-all')
    batch.add_argument('directory', type=Path)
    batch.add_argument('--output', required=True, type=Path)
    batch.add_argument('--config', type=Path, default=Path(__file__).resolve().parent.parent/'configs/recording_0.json')
    batch.add_argument('--topic')
    batch.add_argument('--stride', type=int, default=1)
    batch.add_argument('--limit-per-file', type=int)
    batch.add_argument('--exclude-filtered', action='store_true', help='Optional: omit files whose name contains filtered')
    review = commands.add_parser('review')
    review.add_argument('output', type=Path)
    review.add_argument('--port', type=int, default=8765)
    export = commands.add_parser('export')
    export.add_argument('output', type=Path)
    export.add_argument('--destination', type=Path, required=True)
    kitti = commands.add_parser('export-kitti')
    kitti.add_argument('output', type=Path)
    kitti.add_argument('--destination', required=True, type=Path)
    kitti.add_argument('--mcap', type=Path, help='Override MCAP path after moving a run')
    kitti.add_argument('--image-topic', default='/zed2i/zed_node/left/image_rect_color')
    kitti.add_argument('--info-topic', default='/zed2i/zed_node/left/camera_info')
    kitti.add_argument('--max-image-delta-ms', type=float, default=100)
    kitti.add_argument('--split', choices=['train','val'], default='train')
    defaults = commands.add_parser('set-default-class')
    defaults.add_argument('output', type=Path)
    defaults.add_argument('--class-name', default='Pedestrian')
    team = commands.add_parser('team')
    team.add_argument('directory', type=Path)
    team.add_argument('--cache', type=Path, default=Path('outputs/team'))
    team.add_argument('--config', type=Path, default=Path(__file__).resolve().parent.parent/'configs/recording_0.json')
    team.add_argument('--port', type=int, default=8767)
    team.add_argument('--assignment', type=Path, help='Worker assignment file; limits the server to those MCAPs')
    team.add_argument('--vision', action='store_true', help='Optional pretrained camera detector; requires torch/torchvision')
    account = commands.add_parser('team-user')
    account.add_argument('username')
    account.add_argument('--cache', type=Path, default=Path('outputs/team'))
    te = commands.add_parser('team-export')
    te.add_argument('--cache', type=Path, default=Path('outputs/team'))
    te.add_argument('--record', required=True)
    te.add_argument('--destination', required=True, type=Path)
    dataset = commands.add_parser('team-box-dataset', help='Export one pandas-ready CSV row per saved box')
    dataset.add_argument('--cache', type=Path, default=Path('outputs/team'))
    dataset.add_argument('--destination', required=True, type=Path)
    fit_all = commands.add_parser('team-fit-all-boxes', help='Safely fit every retained review box to nearby object points')
    fit_all.add_argument('--cache', type=Path, default=Path('outputs/team'))
    fit_all.add_argument('--recovery-directory', required=True, type=Path)
    fit_all.add_argument('--apply', action='store_true')
    package = commands.add_parser('team-worker-package')
    package.add_argument('--worker', required=True)
    package.add_argument('--recording', action='append', required=True, help='Exact MCAP filename; repeat for each assignment')
    package.add_argument('--data', required=True, type=Path)
    package.add_argument('--cache', type=Path, default=Path('outputs/team'))
    package.add_argument('--destination', required=True, type=Path)
    package.add_argument('--include-mcaps', action='store_true')
    package.add_argument('--zip', action='store_true')
    result_export = commands.add_parser('team-results-export')
    result_export.add_argument('--project', type=Path, default=Path('.'))
    result_export.add_argument('--destination', required=True, type=Path)
    result_import = commands.add_parser('team-results-import')
    result_import.add_argument('bundle', type=Path)
    result_import.add_argument('--cache', type=Path, default=Path('outputs/team'))
    result_import.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if args.command == 'team-worker-package':
        from .portable import make_worker_package
        result=make_worker_package(Path.cwd(),args.cache,args.data,args.destination,args.worker,args.recording,args.include_mcaps,args.zip)
        print(f'Worker package created: {result}')
    elif args.command == 'team-results-export':
        from .portable import export_worker_results
        count=export_worker_results(args.project,args.destination)
        print(f'Exported {count} changed frame reviews to {args.destination}')
    elif args.command == 'team-results-import':
        from .portable import import_worker_results
        result=import_worker_results(args.bundle,args.cache,args.apply)
        print(json.dumps(result,indent=2))
        if not args.apply:print('Dry run only. Repeat with --apply after checking this report.')
    elif args.command == 'team-user':
        import getpass
        from .team_store import TeamStore
        password = getpass.getpass('New password (at least 12 characters): ')
        if password != getpass.getpass('Confirm password: '):
            raise ValueError('Passwords do not match')
        TeamStore(args.cache/'team.sqlite3').add_user(args.username,password)
        print('Reviewer account saved')
    elif args.command == 'team':
        import uvicorn
        from .team import create_app
        from .team_store import TeamStore
        setup_key=TeamStore(args.cache/'team.sqlite3').setup_token()
        if setup_key:print(f'Private administrator setup: http://127.0.0.1:{args.port}/#setup={setup_key}',flush=True)
        detector = None
        if args.vision:
            from .vision import CameraDetector
            detector = CameraDetector(args.cache/'models')
        recordings=None
        if args.assignment:
            from .portable import load_assignment
            assignment,recordings=load_assignment(args.assignment)
            print(f"Worker {assignment['worker']}: {', '.join(recordings)}",flush=True)
        uvicorn.run(create_app(args.directory,args.cache,args.config,detector,recordings),host='127.0.0.1',port=args.port,workers=1,proxy_headers=False)
    elif args.command == 'team-export':
        from .team import export_team
        export_team(args.cache,args.record,args.destination)
    elif args.command == 'team-box-dataset':
        from .analysis_export import export_box_dataset
        def report(done,total,boxes):print(f'Analysed {done}/{total} reviewed frames · {boxes} boxes',flush=True)
        print(json.dumps(export_box_dataset(args.cache,args.destination,report),indent=2))
    elif args.command == 'team-fit-all-boxes':
        from .bulk_fit import apply_plan,backup_database,create_plan
        stamp=time.strftime('%Y%m%d-%H%M%S');recovery=args.recovery_directory/stamp
        plan=recovery/'bulk_fit_plan.jsonl'
        def planning(done,total,stats):print(f'Planned {done}/{total} frames · {stats["changed_boxes"]} boxes need fitting',flush=True)
        result=create_plan(args.cache,plan,progress=planning)
        if args.apply:
            backup=backup_database(args.cache/'team.sqlite3',recovery/'team-before.sqlite3')
            def applying(done,total,synced):print(f'Applied {done}/{total} changed frames · {synced} KITTI frames refreshed',flush=True)
            result['backup']=str(backup);result['applied']=apply_plan(args.cache,plan,applying)
        else:result['note']='Dry run only; repeat with --apply to update reviews and KITTI labels.'
        print(json.dumps(result,indent=2))
    elif args.command == 'inspect':
        print(json.dumps(inspect_mcap(args.mcap), indent=2))
    elif args.command == 'run':
        process(args)
    elif args.command == 'run-all':
        from .batch import process_directory
        process_directory(args)
    elif args.command == 'review':
        from .review import serve
        serve(args.output, args.port)
    elif args.command == 'export-kitti':
        from .kitti import export_kitti
        export_kitti(args.output, args.destination, args.mcap, args.image_topic, args.info_topic, args.max_image_delta_ms, args.split)
    elif args.command == 'set-default-class':
        from .review import set_default_class
        set_default_class(args.output, args.class_name)
    else:
        from .review import export_verified
        export_verified(args.output, args.destination)


if __name__ == '__main__':
    main()
