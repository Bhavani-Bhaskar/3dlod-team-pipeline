"""Portable worker packages and conflict-checked review result bundles."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time
import zipfile


FORMAT = '3dlod-worker-v1'
RESULT_FORMAT = '3dlod-results-v1'
RECORD_ID = re.compile(r'^[a-f0-9]{16}$')


def record_id(name):
    return hashlib.sha256(Path(name).name.encode()).hexdigest()[:16]


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def review_hash(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def load_assignment(path):
    data=json.loads(Path(path).read_text())
    if data.get('format')!=FORMAT or not isinstance(data.get('recordings'),list):
        raise ValueError('Invalid worker assignment file')
    names=[]
    for item in data['recordings']:
        name=Path(item['name']).name
        if item.get('id')!=record_id(name):raise ValueError(f'Invalid recording ID for {name}')
        names.append(name)
    if not names or len(names)!=len(set(names)):raise ValueError('Assignment must contain unique recordings')
    return data,names


def _copy_code(project,destination):
    destination.mkdir(parents=True)
    for directory in ['auto_labeling','configs','tests']:
        shutil.copytree(project/directory,destination/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['README.md','TEAM_SETUP.md','POINTPILLARS.md','requirements.txt','requirements-dev.txt','.gitignore']:
        source=project/name
        if source.exists():shutil.copy2(source,destination/name)


def _backup_pruned_database(source,destination,records):
    source_db=sqlite3.connect(source);target_db=sqlite3.connect(destination)
    try:source_db.backup(target_db)
    finally:source_db.close();target_db.close()
    placeholders=','.join('?' for _ in records)
    with sqlite3.connect(destination) as db:
        db.execute('BEGIN IMMEDIATE')
        for table in ['reviews','audit','completions','claims','frame_claims']:
            db.execute(f'DELETE FROM {table} WHERE record NOT IN ({placeholders})',records)
        db.execute('DELETE FROM sessions')
        db.execute('DELETE FROM claims')
        db.execute('DELETE FROM frame_claims')


def make_worker_package(project,cache,data_dir,destination,worker,recordings,include_mcaps=False,archive=False):
    project,cache,data_dir,destination=map(Path,(project,cache,data_dir,destination))
    names=[Path(name).name for name in recordings]
    if not worker.strip() or not 1<=len(names)<=4 or len(names)!=len(set(names)):
        raise ValueError('Provide a worker name and one to four unique recordings')
    available={p.name:p for p in data_dir.glob('*.mcap')}
    missing=[name for name in names if name not in available]
    if missing:raise FileNotFoundError('MCAP files not found: '+', '.join(missing))
    ids=[record_id(name) for name in names]
    missing_cache=[rid for rid in ids if not (cache/'records'/rid).is_dir()]
    if missing_cache:raise FileNotFoundError('Cached recording output not found: '+', '.join(missing_cache))
    if destination.exists():raise FileExistsError(f'Destination already exists: {destination}')
    _copy_code(project,destination)
    local_cache=destination/'outputs'/'team';(local_cache/'records').mkdir(parents=True);(local_cache/'kitti').mkdir()
    for rid in ids:
        shutil.copytree(cache/'records'/rid,local_cache/'records'/rid)
        if (cache/'kitti'/rid).is_dir():shutil.copytree(cache/'kitti'/rid,local_cache/'kitti'/rid)
    _backup_pruned_database(cache/'team.sqlite3',local_cache/'team.sqlite3',ids)
    baseline={rid:{} for rid in ids}
    with sqlite3.connect(local_cache/'team.sqlite3') as db:
        for rid,frame,revision in db.execute('SELECT record,frame,revision FROM reviews ORDER BY record,frame'):
            baseline[rid][frame]=revision
    assignment=dict(format=FORMAT,worker=worker,created_at=time.time(),recordings=[{'name':name,'id':rid} for name,rid in zip(names,ids)],baseline=baseline)
    (destination/'worker.json').write_text(json.dumps(assignment,indent=2)+'\n')
    data=destination/'data';data.mkdir()
    if include_mcaps:
        for name in names:shutil.copy2(available[name],data/name)
    else:
        (data/'PLACE_ASSIGNED_MCAPS_HERE.txt').write_text('Copy these exact files into this data folder:\n'+'\n'.join(names)+'\n')
    linux='''#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; .venv/bin/python -m pip install -r requirements.txt; fi
exec .venv/bin/python -m auto_labeling team data --cache outputs/team --assignment worker.json --port "${PORT:-8767}"
'''
    windows='''@echo off
cd /d %~dp0
if not exist .venv\\Scripts\\python.exe (py -3 -m venv .venv && .venv\\Scripts\\python.exe -m pip install -r requirements.txt)
.venv\\Scripts\\python.exe -m auto_labeling team data --cache outputs\\team --assignment worker.json --port 8767
pause
'''
    (destination/'start_linux.sh').write_text(linux);os.chmod(destination/'start_linux.sh',0o755)
    (destination/'start_windows.bat').write_text(windows)
    (destination/'WORKER_README.txt').write_text(f'''3DLOD worker: {worker}

1. Put the assigned MCAP files in data/ using the exact filenames listed there.
2. Linux: run ./start_linux.sh
   Windows: double-click start_windows.bat
3. Open http://127.0.0.1:8767 and review only the assigned recordings.
4. Stop the server before copying, moving or exporting results.
5. Export results from this folder:
   Linux: .venv/bin/python -m auto_labeling team-results-export --project . --destination {worker}-results.zip
   Windows: .venv\\Scripts\\python.exe -m auto_labeling team-results-export --project . --destination {worker}-results.zip
6. Send only the result ZIP back to the dataset owner.
''')
    if archive:
        archive_path=Path(str(destination)+'.zip')
        if archive_path.exists():raise FileExistsError(archive_path)
        shutil.make_archive(str(destination),'zip',destination.parent,destination.name)
        return archive_path
    return destination


def export_worker_results(project,destination):
    project,destination=Path(project),Path(destination)
    assignment,names=load_assignment(project/'worker.json')
    if destination.exists():raise FileExistsError(destination)
    db_path=project/'outputs'/'team'/'team.sqlite3';changes=[]
    with sqlite3.connect(db_path) as db:
        db.row_factory=sqlite3.Row
        for item in assignment['recordings']:
            rid=item['id'];base=assignment['baseline'].get(rid,{})
            for row in db.execute('SELECT frame,revision,data FROM reviews WHERE record=? ORDER BY frame',(rid,)):
                if row['revision']>int(base.get(row['frame'],0)):
                    data=json.loads(row['data']);changes.append(dict(record=rid,frame=row['frame'],base_revision=int(base.get(row['frame'],0)),revision=row['revision'],sha256=review_hash(data),review=data))
    manifest=dict(format=RESULT_FORMAT,worker=assignment['worker'],created_at=time.time(),recordings=assignment['recordings'],changes=[{k:v for k,v in c.items() if k!='review'} for c in changes])
    with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        bundle.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
        for change in changes:bundle.writestr(f"reviews/{change['record']}/{change['frame']}.json",json.dumps(change['review'],indent=2,allow_nan=False)+'\n')
    return len(changes)


def import_worker_results(bundle_path,cache,apply=False):
    from .__main__ import write_json
    from .live_export import materialize
    from .review import validate_review
    bundle_path,cache=Path(bundle_path),Path(cache)
    with zipfile.ZipFile(bundle_path) as bundle:
        manifest=json.loads(bundle.read('manifest.json'))
        if manifest.get('format')!=RESULT_FORMAT:raise ValueError('Invalid result bundle')
        allowed={item['id'] for item in manifest.get('recordings',[]) if item.get('id')==record_id(item.get('name',''))}
        if not allowed:raise ValueError('Result bundle has no valid recording assignment')
        changes=[]
        for item in manifest.get('changes',[]):
            rid,frame=item.get('record',''),item.get('frame','')
            if not RECORD_ID.fullmatch(rid) or not re.fullmatch(r'\d{6}',frame):raise ValueError('Invalid result path')
            if rid not in allowed:raise ValueError('Result contains a recording outside the worker assignment')
            review=json.loads(bundle.read(f'reviews/{rid}/{frame}.json'))
            if review_hash(review)!=item['sha256'] or review.get('frame')!=frame:raise ValueError('Result checksum or frame mismatch')
            changes.append((item,review))
    db_path=cache/'team.sqlite3';ready=[];conflicts=[]
    with sqlite3.connect(db_path) as db:
        db.row_factory=sqlite3.Row
        for item,review in changes:
            row=db.execute('SELECT revision,data FROM reviews WHERE record=? AND frame=?',(item['record'],item['frame'])).fetchone()
            current=row['revision'] if row else 0
            if row and current==item['revision'] and review_hash(json.loads(row['data']))==item['sha256']:continue
            if current!=item['base_revision']:conflicts.append(f"{item['record']}/{item['frame']}: master revision {current}, worker started at {item['base_revision']}")
            elif item['revision']<=item['base_revision']:conflicts.append(f"{item['record']}/{item['frame']}: invalid worker revision")
            else:ready.append((item,review))
    if conflicts:raise ValueError('Merge conflicts:\n'+'\n'.join(conflicts))
    if not apply:return dict(worker=manifest['worker'],changes=len(changes),ready=len(ready),already_imported=len(changes)-len(ready),applied=False)
    missing=[f"{i['record']}/{i['frame']}" for i,_ in ready if not (cache/'records'/i['record']/'proposals'/f"{i['frame']}.json").exists()]
    if missing:raise FileNotFoundError('Master cache is missing frames: '+', '.join(missing))
    for item,review in ready:
        root=cache/'records'/item['record']
        proposal=json.loads((root/'proposals'/f"{item['frame']}.json").read_text())
        config=json.loads((root/'manifest.json').read_text())['config']
        validate_review(review,proposal,config['classes'])
    stamp=time.strftime('%Y%m%d-%H%M%S')
    safe_worker=re.sub(r'[^A-Za-z0-9_.-]+','_',str(manifest.get('worker','worker')))[:60]
    backup=cache/'import_backups'/f'{stamp}-{safe_worker}'
    backup.mkdir(parents=True,exist_ok=False)
    source_db=sqlite3.connect(db_path);backup_db=sqlite3.connect(backup/'team.sqlite3')
    try:source_db.backup(backup_db)
    finally:source_db.close();backup_db.close()
    for item,_ in ready:
        rid,frame=item['record'],item['frame']
        candidates=[
            cache/'records'/rid/'reviews'/f'{frame}.json',
            cache/'kitti'/rid/'training'/'velodyne'/f'{frame}.bin',
            cache/'kitti'/rid/'training'/'label_2'/f'{frame}.txt',
            cache/'kitti'/rid/'training'/'calib'/f'{frame}.txt',
            cache/'kitti'/rid/'training'/'image_2'/f'{frame}.png',
            cache/'kitti'/rid/'review_metadata'/f'{frame}.json',
            cache/'kitti'/rid/'ready'/f'{frame}.json']
        for source in candidates:
            if source.exists():
                relative=source.relative_to(cache);target=backup/relative
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    now=time.time()
    with sqlite3.connect(db_path) as db:
        db.execute('BEGIN IMMEDIATE')
        for item,review in ready:
            encoded=json.dumps(review,allow_nan=False)
            db.execute('INSERT OR REPLACE INTO reviews(record,frame,revision,data) VALUES(?,?,?,?)',(item['record'],item['frame'],item['revision'],encoded))
            db.execute('INSERT INTO audit(record,frame,revision,name,at,data) VALUES(?,?,?,?,?,?)',(item['record'],item['frame'],item['revision'],review.get('reviewer',manifest['worker']),now,encoded))
            if review.get('review_complete'):db.execute('INSERT OR IGNORE INTO completions(record,frame,name,completed_at) VALUES(?,?,?,?)',(item['record'],item['frame'],review.get('reviewer',manifest['worker']),now))
    export_errors=[]
    for item,review in ready:
        root=cache/'records'/item['record'];write_json(root/'reviews'/f"{item['frame']}.json",review)
        try:materialize(root,cache/'kitti'/item['record'],review)
        except Exception as error:export_errors.append(f"{item['record']}/{item['frame']}: {error}")
    return dict(worker=manifest['worker'],changes=len(changes),ready=len(ready),already_imported=len(changes)-len(ready),applied=True,backup=str(backup),export_errors=export_errors)
