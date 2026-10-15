"""Materialize a saved review and its KITTI files on the host."""
import io
import json
import os
import uuid
from pathlib import Path
import numpy as np
from PIL import Image
from .kitti import label_line,calibration_text
from .__main__ import write_json


def atomic(path,content):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temporary.open('wb') as stream:
            stream.write(content);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if temporary.exists():temporary.unlink()


def materialize(root,destination,review):
    root,destination=Path(root),Path(destination);stem=review['frame']
    # Human-readable review is preserved even if camera/calibration prevents export.
    write_json(root/'reviews'/f'{stem}.json',review)
    if not review['review_complete']:return dict(ready=False,reason='Previously saved draft; review and save this frame to export it.')
    camera=review.get('camera',{})
    if not camera.get('overlay_available'):raise ValueError('Review saved, but KITTI export requires valid synchronized camera calibration.')
    transform=np.asarray(camera['transform']);projection=np.asarray(camera['projection'])
    lines=[]
    for box in review['objects']:
        if box['status']=='accepted':lines.append(label_line(box,transform,projection,camera['size'])[0])
    with np.load(root/'points'/f'{stem}.npz') as data:
        points=data['points'];xyzi=np.zeros((len(points),4),dtype='<f4');xyzi[:,:3]=points[:,:3]
        if points.shape[1]>3:xyzi[:,3]=np.nan_to_num(points[:,3],nan=0,posinf=0,neginf=0)
    with Image.open(root/'images'/f'{stem}.jpg') as image:
        buffer=io.BytesIO();image.save(buffer,format='PNG');png=buffer.getvalue()
    # The cached transform already includes rectification: R0=I is equivalent.
    files={f'training/velodyne/{stem}.bin':xyzi.tobytes(),f'training/label_2/{stem}.txt':('\n'.join(lines)+('\n' if lines else '')).encode(),
        f'training/calib/{stem}.txt':calibration_text(projection,np.eye(3),transform).encode(),f'training/image_2/{stem}.png':png,
        f'review_metadata/{stem}.json':json.dumps(review,indent=2,allow_nan=False).encode()}
    ready=destination/'ready'/f'{stem}.json';ready.parent.mkdir(parents=True,exist_ok=True)
    if ready.exists():ready.unlink()
    def splits():
        ids=sorted(f.stem for f in ready.parent.glob('*.json'));body=(''.join(s+'\n' for s in ids)).encode()
        for name in ['train','trainval']:atomic(destination/'ImageSets'/f'{name}.txt',body)
        for name in ['val','test']:
            file=destination/'ImageSets'/f'{name}.txt'
            if not file.exists():atomic(file,b'')
    splits() # Exclude a frame while its files are being replaced.
    for name,content in files.items():atomic(destination/name,content)
    atomic(ready,json.dumps({'revision':review['revision']}).encode());splits()
    atomic(destination/'DATASET_NOTES.txt',b'Custom classes: Pedestrian, Car, Bikes, Trees. Configure the PointPillars loader, anchors and evaluator. FOV_POINTS_ONLY=false; do not filter by KITTI difficulty. Stop reviews before training. Split by recording/session. Images use the cached JPEG converted to PNG. Each recording has its own local frame IDs.\n')
    return dict(ready=True,path=str(destination.resolve()),review_path=str((root/'reviews'/f'{stem}.json').resolve()))
