"""Immutable snapshots of fully reviewed 3DLOD frames for prototype training."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


CLASSES = ('Pedestrian',)
RANGE = (-60.0, -40.0, -5.0, 80.0, 40.0, 6.0)
PILLAR_SIZE = 0.5
OUTPUT_STRIDE = 2


def _review(path):
    data=json.loads(path.read_text())
    if data.get('review_complete') is not True:
        raise ValueError(f'Non-complete review was marked ready: {path}')
    return data


def scan_dataset(cache):
    """Scan ready markers only. Draft and non-materialized frames are excluded."""
    cache=Path(cache);items=[];classes=Counter();excluded=Counter();recordings={};fingerprint=hashlib.sha256()
    for record in sorted((cache/'kitti').glob('*')):
        if not record.is_dir():continue
        metadata=record/'review_metadata';ready=record/'ready';velocity=record/'training'/'velodyne'
        record_items=[];source=''
        for marker in sorted(ready.glob('*.json')):
            review_path=metadata/marker.name;cloud_path=velocity/f'{marker.stem}.bin'
            if not review_path.exists() or not cloud_path.exists():continue
            review=_review(review_path);source=Path(review.get('source_mcap','')).name
            boxes=[]
            for box in review.get('objects',[]):
                if box.get('status')!='accepted':continue
                if box.get('class') not in CLASSES:
                    excluded[box.get('class','unknown')]+=1;continue
                center=np.asarray(box.get('center'),dtype=float);dims=np.asarray(box.get('dimensions'),dtype=float)
                if center.shape!=(3,) or dims.shape!=(3,) or not np.isfinite([*center,*dims,box.get('yaw',np.nan)]).all() or np.any(dims<=0):continue
                boxes.append(dict(class_name=box['class'],center=center.tolist(),dimensions=dims.tolist(),yaw=float(box['yaw'])))
                classes[box['class']]+=1
            revision=json.loads(marker.read_text()).get('revision')
            fingerprint.update(f'{record.name}/{marker.stem}/{revision}\n'.encode())
            item=dict(record=record.name,frame=marker.stem,source=source,cloud=str(cloud_path.resolve()),review=str(review_path.resolve()),boxes=boxes)
            items.append(item);record_items.append(item)
        recordings[record.name]=dict(source=source,frames=len(record_items),boxes=sum(len(x['boxes']) for x in record_items))
    validation_records=sorted(r for r,v in recordings.items() if v['source'].endswith('_0.mcap'))
    if len(validation_records)!=1:
        raise ValueError(f'Expected exactly one MCAP 0 validation recording, found {validation_records}')
    validation=set(validation_records);gold=sorted((x for x in items if x['record'] in validation),key=lambda x:x['frame']);cut=max(1,int(len(gold)*.8))
    train=[x for x in items if x['record'] not in validation]+gold[:cut];val=gold[cut:]
    return dict(format='3dlod-training-snapshot-v1',classes=list(CLASSES),range=list(RANGE),pillar_size=PILLAR_SIZE,
                output_stride=OUTPUT_STRIDE,train=train,validation=val,validation_records=validation_records,
                counts=dict(frames=len(items),train_frames=len(train),validation_frames=len(val),boxes=sum(classes.values()),classes=dict(classes),excluded_labels=dict(excluded)),
                recordings=recordings,fingerprint=fingerprint.hexdigest(),policy='Pedestrian accepted boxes only; ready, fully reviewed frames; first 80% of MCAP 0 trains and final contiguous 20% validates')


def public_audit(snapshot):
    return {k:v for k,v in snapshot.items() if k not in ('train','validation')}


def save_snapshot(cache,path):
    snapshot=scan_dataset(cache);Path(path).write_text(json.dumps(snapshot,indent=2)+'\n');return snapshot
