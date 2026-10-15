"""Export reviewed boxes to calibrated KITTI-style files, retaining every accepted box."""
import io
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .__main__ import write_json
from .poses import PoseBuffer
from .review import reviewed_frames


def wrap(angle):
    return float((angle + np.pi) % (2*np.pi) - np.pi)


def corners(box):
    l,w,h = np.asarray(box['dimensions'])/2
    yaw = box['yaw']
    rotation = np.array([[np.cos(yaw),-np.sin(yaw),0], [np.sin(yaw),np.cos(yaw),0], [0,0,1]])
    local = np.array([[x,y,z] for z in [-h,h] for x,y in [(-l,-w),(l,-w),(l,w),(-l,w)]])
    return local @ rotation.T + box['center']


def label_line(box, transform, projection, image_size):
    """Return 15 KITTI fields and explicit metadata about unobserved 2D attributes."""
    length,width,height = box['dimensions']
    # KITTI cannot encode roll/pitch. Never silently misrepresent a tilted cuboid.
    if not np.allclose(transform[:3,:3] @ [0,0,1], [0,-1,0], atol=1e-3):
        raise ValueError('Processing Z axis must map to rectified camera -Y for yaw-only KITTI boxes')
    bottom = np.array(box['center'], dtype=float) - [0,0,height/2]
    location = transform[:3,:3] @ bottom + transform[:3,3]
    axis = transform[:3,:3] @ [np.cos(box['yaw']),np.sin(box['yaw']),0]
    rotation_y = wrap(np.arctan2(-axis[2],axis[0]))
    alpha = wrap(rotation_y - np.arctan2(location[0],location[2]))
    camera_corners = corners(box) @ transform[:3,:3].T + transform[:3,3]
    near = 0.01
    visible_points = list(camera_corners[camera_corners[:,2] >= near])
    edges = [(i,(i+1)%4) for i in range(4)] + [(4+i,4+(i+1)%4) for i in range(4)] + [(i,i+4) for i in range(4)]
    for i,j in edges:
        a,b = camera_corners[i], camera_corners[j]
        if (a[2] < near) != (b[2] < near):
            visible_points.append(a + (near-a[2])/(b[2]-a[2])*(b-a))
    bbox, truncated, image_visible = [-1.,-1.,-1.,-1.], -1., False
    if visible_points:
        xyz = np.array(visible_points)
        projected = np.column_stack([xyz,np.ones(len(xyz))]) @ projection.T
        if np.any(projected[:,2] <= 0):
            raise ValueError('Projection has invalid depth')
        uv = projected[:,:2]/projected[:,2,None]
        low,high = uv.min(axis=0),uv.max(axis=0)
        w,h = image_size
        clipped_low,clipped_high = np.maximum(low,[0,0]),np.minimum(high,[w-1,h-1])
        if np.all(clipped_high > clipped_low):
            bbox = [*clipped_low.tolist(),*clipped_high.tolist()]
            area = np.prod(high-low)
            truncated = float(np.clip(1-np.prod(clipped_high-clipped_low)/max(area,1e-9),0,1))
            image_visible = True
    # KITTI occlusion=3 means unknown, rather than falsely declaring every object visible.
    values = [truncated,3,alpha,*bbox,height,width,length,*location.tolist(),rotation_y]
    line = box['class'] + ' ' + ' '.join(str(int(v)) if i==1 else f'{v:.8f}' for i,v in enumerate(values))
    return line, dict(id=box['id'],track_id=box.get('track_id'),image_visible=image_visible,
                      occlusion='unknown',bbox_source='projected_3d_extent' if image_visible else 'unavailable',
                      lidar_center=box['center'], lidar_dimensions=box['dimensions'], lidar_yaw=box['yaw'])


def image_png(msg):
    enc = msg.encoding.lower()
    channels = {'rgb8':3,'bgr8':3,'rgba8':4,'bgra8':4,'mono8':1}.get(enc)
    if channels is None:
        raise ValueError(f'Unsupported camera encoding {enc}')
    if msg.step < msg.width*channels:
        raise ValueError('Invalid image row stride')
    data = np.frombuffer(bytes(msg.data),dtype=np.uint8).reshape(msg.height,msg.step)
    pixels = data[:,:msg.width*channels].reshape(msg.height,msg.width,channels)
    if enc in ['bgr8','bgra8']:
        pixels = pixels[:,:,[2,1,0]]
    elif channels==4:
        pixels = pixels[:,:,:3]
    elif channels==1:
        pixels = np.repeat(pixels,3,axis=2)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer,format='PNG')
    return buffer.getvalue()


def camera_assets(source, reviews, image_topic, info_topic, tolerance_ms):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    targets = [r['sensor_time_ns'] or r['log_time_ns'] for r in reviews]
    chosen = [None]*len(reviews)
    infos = []
    with open(source,'rb') as stream:
        for _,channel,record,msg in make_reader(stream,decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=[image_topic,info_topic]):
            stamp = int(msg.header.stamp.sec)*10**9 + int(msg.header.stamp.nanosec)
            stamp = stamp or record.log_time
            if channel.topic==info_topic:
                infos.append((stamp,msg))
                continue
            changes = [i for i,t in enumerate(targets) if abs(stamp-t)<=tolerance_ms*1e6 and
                       (chosen[i] is None or abs(stamp-t)<chosen[i]['delta_ns'])]
            if changes:
                png = image_png(msg)
                for i in changes:
                    chosen[i] = dict(delta_ns=abs(stamp-targets[i]),stamp_ns=stamp,png=png,
                                     width=msg.width,height=msg.height,frame=msg.header.frame_id.lstrip('/'))
    if not infos:
        raise ValueError(f'No CameraInfo on {info_topic}')
    for review,asset in zip(reviews,chosen):
        if asset is None:
            raise ValueError(f'No synchronized camera image for frame {review["frame"]}; increase tolerance only after inspecting timing')
        options = [(t,m) for t,m in infos if m.header.frame_id.lstrip('/')==asset['frame']]
        if not options:
            raise ValueError('Image and CameraInfo frame IDs do not match')
        stamp,info = min(options,key=lambda item:abs(item[0]-asset['stamp_ns']))
        if abs(stamp-asset['stamp_ns'])>tolerance_ms*1e6:
            raise ValueError('No synchronized CameraInfo')
        if (info.width,info.height)!=(asset['width'],asset['height']):
            raise ValueError('CameraInfo and image dimensions differ')
        asset['P'] = np.asarray(info.p,dtype=float).reshape(3,4)
        asset['R'] = np.asarray(info.r,dtype=float).reshape(3,3)
        if not np.isfinite(asset['P']).all() or abs(np.linalg.det(asset['P'][:,:3]))<1e-9:
            raise ValueError('Invalid camera projection')
    return chosen


def calibration_text(projection, rectification, sensor_to_camera):
    data = {f'P{i}':(projection if i==2 else np.zeros((3,4))) for i in range(4)}
    # Only P2 represents a recorded camera; unused projection slots are zero.
    data.update(R0_rect=rectification,Tr_velo_to_cam=sensor_to_camera[:3,:])
    return '\n'.join(k+': '+' '.join(f'{x:.12e}' for x in np.asarray(v).ravel()) for k,v in data.items())+'\n'


def export_kitti(root,destination,mcap=None,image_topic='/zed2i/zed_node/left/image_rect_color',
                 info_topic='/zed2i/zed_node/left/camera_info',tolerance_ms=100,split='train'):
    root,destination = Path(root),Path(destination)
    if destination.exists():
        raise FileExistsError('Use a new KITTI destination; existing datasets are never overwritten')
    if not np.isfinite(tolerance_ms) or tolerance_ms<=0:
        raise ValueError('Image synchronization tolerance must be positive')
    manifest = json.loads((root/'manifest.json').read_text())
    reviews = reviewed_frames(root,manifest)
    if mcap is not None and len({r.get('source_mcap',manifest['source']) for r in reviews})>1:
        raise ValueError('--mcap overrides are only supported for a single-recording export')
    groups = defaultdict(list)
    for review in reviews:
        source = str(Path(mcap or review.get('source_mcap',manifest['source'])))
        groups[source].append(review)
    assets_by_frame, transforms_by_frame = {}, {}
    for source,source_reviews in groups.items():
        assets = camera_assets(source,source_reviews,image_topic,info_topic,tolerance_ms)
        poses = PoseBuffer(source)
        for review,asset in zip(source_reviews,assets):
            poses.world = asset['frame']
            stamp = review['sensor_time_ns'] or review['log_time_ns']
            transform = poses.lookup(review['sensor_frame'],stamp)
            if transform is None:
                raise ValueError(f'No LiDAR-to-camera TF for {review["frame"]}')
            assets_by_frame[review['frame']] = asset
            transforms_by_frame[review['frame']] = transform
    processing_to_sensor = np.linalg.inv(np.asarray(manifest['config']['sensor_to_processing'],dtype=float))
    prepared = []
    for review in reviews:
        asset = assets_by_frame[review['frame']]
        sensor_to_camera = transforms_by_frame[review['frame']]
        processing_to_camera = sensor_to_camera @ processing_to_sensor
        rect = np.eye(4);rect[:3,:3] = asset['R']
        transform = rect @ processing_to_camera
        lines,metadata = [],[]
        for box in review['objects']:
            if box['status']=='accepted':
                line,meta = label_line(box,transform,asset['P'],(asset['width'],asset['height']))
                lines.append(line);metadata.append(meta)
        prepared.append((review,asset,processing_to_camera,lines,metadata))
    destination.mkdir(parents=True)
    for sub in ['training/velodyne','training/label_2','training/calib','training/image_2','ImageSets','review_metadata']:
        (destination/sub).mkdir(parents=True)
    index=[]; outside=0
    for review,asset,transform,lines,metadata in prepared:
        stem=review['frame'];index.append(stem)
        with np.load(root/'points'/f'{stem}.npz') as data:
            points=data['points']
            xyzi=np.zeros((len(points),4),dtype='<f4');xyzi[:,:3]=points[:,:3]
            if points.shape[1]>3:xyzi[:,3]=np.nan_to_num(points[:,3],nan=0,posinf=0,neginf=0)
        xyzi.tofile(destination/'training/velodyne'/f'{stem}.bin')
        (destination/'training/label_2'/f'{stem}.txt').write_text('\n'.join(lines)+ ('\n' if lines else ''))
        (destination/'training/calib'/f'{stem}.txt').write_text(calibration_text(asset['P'],asset['R'],transform))
        (destination/'training/image_2'/f'{stem}.png').write_bytes(asset['png'])
        outside+=sum(not b['image_visible'] for b in metadata)
        write_json(destination/'review_metadata'/f'{stem}.json',dict(frame=stem,objects=metadata,
                   image_stamp_ns=asset['stamp_ns'],image_delta_ms=asset['delta_ns']/1e6,reviewed_at=review.get('reviewed_at'),
                   source_mcap=review.get('source_mcap',manifest['source']),source_index=review['source_index']))
    for name in ['train','val','test','trainval']:
        ids=index if name==split or (name=='trainval' and split in ['train','val']) else []
        (destination/'ImageSets'/f'{name}.txt').write_text(''.join(i+'\n' for i in ids))
    write_json(destination/'dataset.json',dict(format='KITTI-style',state='complete',sources=list(groups),
               frames=index,split=split,accepted_boxes=sum(len(p[3]) for p in prepared),
               outside_camera_boxes=outside,config=manifest['config'],
               note='Only P2 is a real camera. Occlusion is unknown (3). 2D boxes are projected cuboid extents; unavailable 2D boxes use -1. No official KITTI difficulty ground truth.',
               training_note='Use LiDAR-only PointPillars, FOV_POINTS_ONLY=false, and do not filter these annotations by KITTI difficulty. Split by recording.'))
    print(f'Exported {len(index)} reviewed frames to {destination}; {outside} boxes have no visible camera projection')
