"""Dataset-wide guarded cuboid fitting with a reversible change journal."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from .storage import load_points

from .__main__ import write_json
from .geometry import count_points_in_box, fit_box_to_object_points
from .kitti import label_line
from .live_export import atomic


ACTIVE_STATUSES = ('accepted', 'rejected', 'pending')


def _nearby_boxes(box, objects):
    center=np.asarray(box['center'],dtype=float);dimensions=np.asarray(box['dimensions'],dtype=float)
    radius=float(np.linalg.norm(dimensions[:2])/2+1.0)
    result=[]
    for other in objects:
        if other is box or other.get('status')=='deleted':continue
        other_center=np.asarray(other.get('center',[np.inf]*3),dtype=float)
        other_dimensions=np.asarray(other.get('dimensions',[0,0,0]),dtype=float)
        if np.linalg.norm(other_center[:2]-center[:2])<=radius+np.linalg.norm(other_dimensions[:2])/2:
            result.append(other)
    return result


def create_plan(cache, plan_path, statuses=ACTIVE_STATUSES, progress=None):
    """Calculate all safe expansions and store old/new reviews outside outputs."""
    cache=Path(cache);plan_path=Path(plan_path);plan_path.parent.mkdir(parents=True,exist_ok=True)
    database=cache/'team.sqlite3'
    connection=sqlite3.connect(f'file:{database.resolve()}?mode=ro',uri=True)
    connection.row_factory=sqlite3.Row
    try:reviews=list(connection.execute('SELECT record,frame,revision,data FROM reviews ORDER BY record,frame'))
    finally:connection.close()
    temporary=plan_path.with_name(plan_path.name+'.tmp')
    totals=dict(reviews=len(reviews),examined_boxes=0,changed_reviews=0,changed_boxes=0,
                added_points=0,statuses=list(statuses),by_class={},by_status={})
    with temporary.open('w') as output:
        output.write(json.dumps({'type':'3dlod-bulk-fit-plan-v1','created_at':time.time(),
                                 'cache':str(cache.resolve()),'statuses':list(statuses)})+'\n')
        for number,row in enumerate(reviews,1):
            root=cache/'records'/row['record']
            try:points=np.asarray(load_points(root,row['frame']))[:,:3]
            except FileNotFoundError:continue
            original=json.loads(row['data']);updated=deepcopy(original)
            plane=(updated.get('stats') or {}).get('ground_plane')
            if plane is None:
                proposal=root/'proposals'/f"{row['frame']}.json"
                if proposal.exists():plane=(json.loads(proposal.read_text()).get('stats') or {}).get('ground_plane')
            changes=[]
            for box in updated.get('objects',[]):
                if box.get('status') not in statuses:continue
                if 'automatic_point_fit_applied' in (box.get('flags') or []):continue
                totals['examined_boxes']+=1
                result=fit_box_to_object_points(points,box,_nearby_boxes(box,updated['objects']),plane)
                if not result['changed']:continue
                before={'center':deepcopy(box['center']),'dimensions':deepcopy(box['dimensions']),
                        'num_points':box.get('num_points')}
                box['center']=result['center'];box['dimensions']=result['dimensions']
                box['num_points']=count_points_in_box(points,box,plane)
                box['flags']=list(dict.fromkeys([*(box.get('flags') or []),'automatic_point_fit_applied']))
                box['automatic_point_fit']={'version':1,'before':before,
                    'support_points':result['support_points'],'added_points':result['added_points']}
                changes.append({'box_id':box.get('id'),'class':box.get('class'),'status':box.get('status'),
                                'before':before,'after':{'center':box['center'],'dimensions':box['dimensions'],
                                                       'num_points':box['num_points']},
                                'added_points':result['added_points']})
                totals['changed_boxes']+=1;totals['added_points']+=result['added_points']
                totals['by_class'][box.get('class','')]=totals['by_class'].get(box.get('class',''),0)+1
                totals['by_status'][box.get('status','')]=totals['by_status'].get(box.get('status',''),0)+1
            if changes:
                totals['changed_reviews']+=1
                output.write(json.dumps({'type':'review','record':row['record'],'frame':row['frame'],
                    'old_revision':row['revision'],'old_data':original,'new_data':updated,'changes':changes},
                    allow_nan=False,separators=(',',':'))+'\n')
            if progress and (number%250==0 or number==len(reviews)):progress(number,len(reviews),totals)
    temporary.replace(plan_path)
    summary_path=plan_path.with_suffix('.summary.json');write_json(summary_path,totals)
    return dict(totals,path=str(plan_path),summary_path=str(summary_path))


def backup_database(database, destination):
    """Make a consistent SQLite backup without copying or changing output files."""
    database=Path(database);destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    source=sqlite3.connect(database);target=sqlite3.connect(destination)
    try:source.backup(target)
    finally:target.close();source.close()
    return destination


def _entries(plan_path):
    with Path(plan_path).open() as source:
        header=json.loads(next(source))
        if header.get('type')!='3dlod-bulk-fit-plan-v1':raise ValueError('Invalid bulk fit plan')
        for line in source:
            entry=json.loads(line)
            if entry.get('type')=='review':yield entry


def create_correction_plan(cache, original_plan_path, correction_path, progress=None):
    """Recompute an applied plan from its original reviews after fitter changes."""
    cache=Path(cache);correction_path=Path(correction_path);correction_path.parent.mkdir(parents=True,exist_ok=True)
    original_entries=list(_entries(original_plan_path));database=cache/'team.sqlite3'
    connection=sqlite3.connect(f'file:{database.resolve()}?mode=ro',uri=True);connection.row_factory=sqlite3.Row
    temporary=correction_path.with_name(correction_path.name+'.tmp');changed_reviews=changed_boxes=0
    try:
        with temporary.open('w') as output:
            output.write(json.dumps({'type':'3dlod-bulk-fit-plan-v1','created_at':time.time(),
                                     'cache':str(cache.resolve()),'correction_of':str(original_plan_path)})+'\n')
            for number,entry in enumerate(original_entries,1):
                row=connection.execute('SELECT revision,data FROM reviews WHERE record=? AND frame=?',
                                       (entry['record'],entry['frame'])).fetchone()
                if row is None or row['revision']!=entry['old_revision']+1:
                    raise RuntimeError(f"Review changed after bulk fitting: {entry['record']}/{entry['frame']}")
                current=json.loads(row['data']);corrected=deepcopy(entry['old_data'])
                root=cache/'records'/entry['record'];points=np.asarray(load_points(root,entry['frame']))[:,:3]
                plane=(corrected.get('stats') or {}).get('ground_plane')
                if plane is None:
                    proposal=root/'proposals'/f"{entry['frame']}.json"
                    if proposal.exists():plane=(json.loads(proposal.read_text()).get('stats') or {}).get('ground_plane')
                for box in corrected.get('objects',[]):
                    if box.get('status') not in ACTIVE_STATUSES:continue
                    result=fit_box_to_object_points(points,box,_nearby_boxes(box,corrected['objects']),plane)
                    if not result['changed']:continue
                    before={'center':deepcopy(box['center']),'dimensions':deepcopy(box['dimensions']),
                            'num_points':box.get('num_points')}
                    box['center']=result['center'];box['dimensions']=result['dimensions']
                    box['num_points']=count_points_in_box(points,box,plane)
                    box['flags']=list(dict.fromkeys([*(box.get('flags') or []),'automatic_point_fit_applied']))
                    box['automatic_point_fit']={'version':1,'before':before,
                        'support_points':result['support_points'],'added_points':result['added_points']}
                current_boxes={box.get('id'):box for box in current.get('objects',[])};changes=[]
                for box in corrected.get('objects',[]):
                    old=current_boxes.get(box.get('id'))
                    if old is None:continue
                    fields=('center','dimensions','num_points')
                    if any(old.get(field)!=box.get(field) for field in fields):
                        changes.append({'box_id':box.get('id'),'class':box.get('class'),'status':box.get('status'),
                                        'before':{field:old.get(field) for field in fields},
                                        'after':{field:box.get(field) for field in fields}})
                if changes:
                    changed_reviews+=1;changed_boxes+=len(changes)
                    output.write(json.dumps({'type':'review','record':entry['record'],'frame':entry['frame'],
                        'old_revision':row['revision'],'old_data':current,'new_data':corrected,'changes':changes},
                        allow_nan=False,separators=(',',':'))+'\n')
                if progress and (number%250==0 or number==len(original_entries)):
                    progress(number,len(original_entries),changed_reviews,changed_boxes)
    finally:connection.close()
    temporary.replace(correction_path)
    return {'path':str(correction_path),'examined_reviews':len(original_entries),
            'changed_reviews':changed_reviews,'changed_boxes':changed_boxes}


def _sync_review(cache, record, frame, review):
    root=cache/'records'/record;write_json(root/'reviews'/f'{frame}.json',review)
    destination=cache/'kitti'/record;ready=destination/'ready'/f'{frame}.json'
    if not ready.exists():return False
    camera=review.get('camera') or {}
    if not camera.get('overlay_available'):
        raise ValueError(f'Frame {record}/{frame} is ready but has no calibrated camera')
    transform=np.asarray(camera['transform']);projection=np.asarray(camera['projection'])
    lines=[]
    for box in review.get('objects',[]):
        if box.get('status')=='accepted':lines.append(label_line(box,transform,projection,camera['size'])[0])
    atomic(destination/'training'/'label_2'/f'{frame}.txt',
           ('\n'.join(lines)+('\n' if lines else '')).encode())
    atomic(destination/'review_metadata'/f'{frame}.json',json.dumps(review,indent=2,allow_nan=False).encode())
    atomic(ready,json.dumps({'revision':review['revision']}).encode())
    return True


def apply_plan(cache, plan_path, progress=None):
    """Apply a precomputed plan if every review still has its planned revision."""
    cache=Path(cache);entries=list(_entries(plan_path));database=cache/'team.sqlite3';now=time.time()
    connection=sqlite3.connect(database,timeout=60);connection.row_factory=sqlite3.Row
    applied=[]
    try:
        connection.execute('BEGIN IMMEDIATE')
        for entry in entries:
            current=connection.execute('SELECT revision FROM reviews WHERE record=? AND frame=?',
                                       (entry['record'],entry['frame'])).fetchone()
            if current is None or current['revision']!=entry['old_revision']:
                raise RuntimeError(f"Review changed after planning: {entry['record']}/{entry['frame']}")
        for entry in entries:
            revision=entry['old_revision']+1;review=entry['new_data']
            review.update(revision=revision,reviewer='bulk-point-fit',bulk_point_fit_at=now,
                          bulk_point_fit_boxes=len(entry['changes']))
            encoded=json.dumps(review,allow_nan=False,separators=(',',':'))
            connection.execute('UPDATE reviews SET revision=?,data=? WHERE record=? AND frame=?',
                               (revision,encoded,entry['record'],entry['frame']))
            connection.execute('INSERT INTO audit(record,frame,revision,name,at,data) VALUES(?,?,?,?,?,?)',
                               (entry['record'],entry['frame'],revision,'bulk-point-fit',now,encoded))
            applied.append((entry['record'],entry['frame'],review))
        connection.commit()
    except Exception:
        connection.rollback();raise
    finally:connection.close()
    synced=0
    for number,(record,frame,review) in enumerate(applied,1):
        synced+=_sync_review(cache,record,frame,review)
        if progress and (number%250==0 or number==len(applied)):progress(number,len(applied),synced)
    return {'changed_reviews':len(applied),'kitti_frames_refreshed':synced,
            'applied_at':datetime.now(timezone.utc).isoformat()}
