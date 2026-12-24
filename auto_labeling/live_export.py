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
from .storage import image_path,load_points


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
    # Human-readable review is preserved regardless of camera availability.
    write_json(root/'reviews'/f'{stem}.json',review)
    if not review['review_complete']:return dict(ready=False,reason='Previously saved draft; review and save this frame to export it.')
    camera=review.get('camera',{})
    points=load_points(root,stem);xyzi=np.zeros((len(points),4),dtype='<f4');xyzi[:,:3]=points[:,:3]
    if points.shape[1]>3:xyzi[:,3]=np.nan_to_num(points[:,3],nan=0,posinf=0,neginf=0)
    labels=[{'id':box['id'],'class':box['class'],'center':box['center'],
             'dimensions':box['dimensions'],'yaw':box['yaw'],
             'source':box.get('class_source') or box.get('source') or 'reviewed',
             'flags':box.get('flags',[]),'import_provenance':box.get('import_provenance'),
             'reviewer':review.get('reviewer'),'revision':review['revision']}
            for box in review['objects'] if box['status']=='accepted']
    files={f'training/velodyne/{stem}.bin':xyzi.tobytes(),
           f'training/lidar_labels/{stem}.json':json.dumps({'frame':stem,'coordinate_frame':'processing',
               'review_complete':True,'labels':labels},indent=2,allow_nan=False).encode(),
           f'review_metadata/{stem}.json':json.dumps(review,indent=2,allow_nan=False).encode()}
    kitti_ready=bool(camera.get('overlay_available'))
    if kitti_ready:
        try:
            transform=np.asarray(camera['transform']);projection=np.asarray(camera['projection'])
            lines=[label_line(box,transform,projection,camera['size'])[0]
                   for box in review['objects'] if box['status']=='accepted']
            with Image.open(image_path(root,stem)) as image:
                buffer=io.BytesIO();image.save(buffer,format='PNG');png=buffer.getvalue()
            # The cached transform already includes rectification: R0=I is equivalent.
            files.update({f'training/label_2/{stem}.txt':('\n'.join(lines)+('\n' if lines else '')).encode(),
                f'training/calib/{stem}.txt':calibration_text(projection,np.eye(3),transform).encode(),
                f'training/image_2/{stem}.png':png})
        except (KeyError,ValueError,OSError,TypeError):
            # A camera-side issue must not prevent LiDAR labels from being saved.
            kitti_ready=False
    ready=destination/'ready'/f'{stem}.json';ready.parent.mkdir(parents=True,exist_ok=True)
    if ready.exists():ready.unlink()
    def splits():
        ids=[]
        for marker in ready.parent.glob('*.json'):
            state=json.loads(marker.read_text())
            camera_ready=state.get('kitti_ready')
            if camera_ready is None:
                camera_ready=all((destination/'training'/folder/f'{marker.stem}.{extension}').exists()
                    for folder,extension in [('image_2','png'),('label_2','txt'),('calib','txt')])
            if camera_ready:ids.append(marker.stem)
        body=(''.join(s+'\n' for s in sorted(ids))).encode()
        for name in ['train','trainval']:atomic(destination/'ImageSets'/f'{name}.txt',body)
        for name in ['val','test']:
            file=destination/'ImageSets'/f'{name}.txt'
            if not file.exists():atomic(file,b'')
    splits() # Exclude a frame while its files are being replaced.
    for name,content in files.items():atomic(destination/name,content)
    atomic(ready,json.dumps({'revision':review['revision'],'kitti_ready':kitti_ready}).encode());splits()
    atomic(destination/'DATASET_NOTES.txt',b'LiDAR-native labels are in training/lidar_labels. Camera KITTI assets exist only for frames with valid calibration. Do not treat ImageSets/train.txt as a leakage-safe split; use the versioned workflow export.\n')
    return dict(ready=True,kitti_ready=kitti_ready,path=str(destination.resolve()),review_path=str((root/'reviews'/f'{stem}.json').resolve()))
