"""On-demand recording indexes and independently cached frame proposals."""
import bisect
import hashlib
import io
import json
from pathlib import Path
import struct
import threading
import time
import numpy as np
from PIL import Image
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from .__main__ import write_json, validate_config
from .geometry import propose
from .mcap_io import pointcloud_array
from .kitti import image_png, label_line
from .poses import PoseBuffer

CLOUD = '/point_cloud_raw'
IMAGE = '/zed2i/zed_node/left/image_rect_color'
INFO = '/zed2i/zed_node/left/camera_info'


def excluded(path):
    return Path(path).name.endswith('_10_filtered.mcap')


def header_stamp(data, fallback):
    """PointCloud2, Image and CameraInfo all start with Header in ROS2 CDR."""
    if len(data)<12 or data[:2] not in (b'\x00\x00',b'\x00\x01'):
        raise ValueError('Expected ROS2 CDR v1 encoding with a leading Header')
    sec,nsec=struct.unpack_from('<iI' if data[1]==1 else '>iI',data,4)
    if nsec>=10**9:
        raise ValueError('Invalid ROS timestamp')
    return sec*10**9+nsec or fallback


def nearest(entries, stamp, tolerance_ns):
    if not entries:return None
    stamps=[e['stamp_ns'] for e in entries]
    i=bisect.bisect_left(stamps,stamp)
    candidates=[entries[j] for j in (i-1,i) if 0<=j<len(entries)]
    best=min(candidates,key=lambda e:abs(e['stamp_ns']-stamp))
    return best if abs(best['stamp_ns']-stamp)<=tolerance_ns else None


def decode_at(source,topic,entry):
    with open(source,'rb') as stream:
        records=make_reader(stream,decoder_factories=[DecoderFactory()]).iter_decoded_messages(
            topics=[topic],start_time=entry['log_ns'],end_time=entry['log_ns']+1)
        for ordinal,(_,_,_,msg) in enumerate(records):
            if ordinal==entry.get('ordinal',0):return msg
    raise ValueError('Indexed message is no longer available; source file may have changed')


def triage(box,plane):
    """Rank geometric evidence, never infer a confirmed semantic class."""
    l,w,h=box['dimensions']; reasons=[]
    person=.55<=h<=2.6 and .15<=w<=1.25 and .2<=l<=1.6
    vehicle=1.6<=l<=15 and .6<=w<=3.5 and .6<=h<=4.0
    if person:category='person_geometry'
    elif vehicle:category='vehicle_geometry'
    else:category='uncertain_geometry';reasons.append('size_not_typical_of_person_or_vehicle')
    if h<.55:reasons.append('short_structure')
    if h>2.6 and w<.5:reasons.append('pole_or_trunk_shape')
    if l>2 and h<.5:reasons.append('flat_ground_remnant')
    if plane is not None:
        n=np.asarray(plane[:3]);bottom=np.asarray(box['center'])-[0,0,h/2]
        distance=abs(float(bottom@n+plane[3]))/np.linalg.norm(n)
        if distance>.65:reasons.append('base_far_from_estimated_ground')
    box['geometry_category']=category
    box['review_priority']='uncertain' if reasons else 'candidate'
    box['flags'].extend(reasons)
    return box


class LazyCatalog:
    def __init__(self,directory,cache,config,detector=None,include_names=None):
        self.directory=Path(directory).resolve();self.cache=Path(cache).resolve()
        self.cfg=json.loads(Path(config).read_text());validate_config(self.cfg)
        self.cache.mkdir(parents=True,exist_ok=True)
        self.detector=detector;self.locks={};self.guard=threading.Lock()
        # Startup reads names/stat only: no MCAP data or proposals.
        available={p.name:p for p in sorted(self.directory.glob('*.mcap')) if not excluded(p)}
        if include_names is not None:
            requested=[Path(name).name for name in include_names]
            missing=[name for name in requested if name not in available]
            if missing:raise FileNotFoundError('Assigned MCAP files not found in data folder: '+', '.join(missing))
            paths=[available[name] for name in requested]
        else:paths=list(available.values())
        self.sources={hashlib.sha256(p.name.encode()).hexdigest()[:16]:p for p in paths}

    def lock(self,key):
        with self.guard:return self.locks.setdefault(key,threading.RLock())

    def root(self,key):
        if key not in self.sources:raise KeyError('Unknown recording')
        return self.cache/'records'/key

    def frame_count(self,key):
        # Read MCAP footer statistics only; never decode clouds or generate proposals.
        with self.lock(key):
            source=self.sources[key];stat=source.stat();identity=(stat.st_size,stat.st_mtime_ns)
            if not hasattr(self,'counts'):self.counts={}
            if key in self.counts and self.counts[key][0]==identity:return self.counts[key][1]
            index=self.root(key)/'index.json'
            if index.exists():total=len(json.loads(index.read_text())['cloud'])
            else:
                try:
                    with source.open('rb') as stream:summary=make_reader(stream).get_summary()
                    total=sum(summary.statistics.channel_message_counts.get(c.id,0) for c in summary.channels.values() if c.topic==CLOUD) if summary and summary.statistics else None
                except Exception:total=None
            self.counts[key]=(identity,total)
            return total

    def identity(self,key):
        p=self.sources[key];s=p.stat()
        return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,config=self.cfg,detector=bool(self.detector))

    def index(self,key):
        with self.lock(key):
            root=self.root(key);index_path=root/'index.json'
            if index_path.exists():
                result=json.loads(index_path.read_text())
                if result['identity']!=self.identity(key):
                    raise ValueError('Source/configuration changed. Use a new cache directory to preserve existing reviews.')
                return result
            started=time.monotonic();p=self.sources[key]
            streams={CLOUD:[],IMAGE:[],INFO:[]};last={};duplicates={}
            with p.open('rb') as file:
                for schema,channel,message in make_reader(file).iter_messages(topics=list(streams)):
                    if channel.message_encoding!='cdr':raise ValueError('Expected ROS2 CDR messages')
                    topic=channel.topic
                    expected={CLOUD:'PointCloud2',IMAGE:'Image',INFO:'CameraInfo'}[topic]
                    if schema is None or schema.name.split('/')[-1]!=expected:raise ValueError('Unexpected topic schema')
                    duplicates[topic]=duplicates.get(topic,0)+1 if last.get(topic)==message.log_time else 0
                    last[topic]=message.log_time
                    streams[topic].append(dict(log_ns=message.log_time,stamp_ns=header_stamp(message.data,message.log_time),ordinal=duplicates[topic]))
            if not streams[CLOUD]:raise ValueError(f'No {CLOUD} messages')
            for sub in ['points','proposals','reviews','images']:(root/sub).mkdir(parents=True,exist_ok=True)
            entries=[dict(frame=f'{i:06d}',source_index=i,log_time_ns=e['log_ns'],sensor_time_ns=e['stamp_ns']) for i,e in enumerate(streams[CLOUD])]
            write_json(root/'manifest.json',dict(version=2,state='lazy',source=str(p),config=self.cfg,frames=entries,
                       conventions={'coordinates':'processing frame, meters, right handed, +Z up','center':'geometric center','dimensions':'length,width,height','yaw':'radians around +Z'}))
            result=dict(identity=self.identity(key),cloud=streams[CLOUD],images=sorted(streams[IMAGE],key=lambda e:e['stamp_ns']),
                        infos=sorted(streams[INFO],key=lambda e:e['stamp_ns']),index_seconds=round(time.monotonic()-started,3))
            write_json(index_path,result)
            return result

    def frame(self,key,number):
        with self.lock(key):
            idx=self.index(key);root=self.root(key)
            if not 0<=number<len(idx['cloud']):raise ValueError('Frame index out of range')
            stem=f'{number:06d}';proposal=root/'proposals'/f'{stem}.json'
            if proposal.exists():return json.loads(proposal.read_text())
            started=time.monotonic();entry=idx['cloud'][number];source=self.sources[key]
            msg=decode_at(source,CLOUD,entry);points,names=pointcloud_array(msg)
            p,boxes,stats=propose(points,self.cfg)
            for box in boxes:
                triage(box,stats['ground_plane']);box['flags'].append('semantic_class_unverified')
            boxes.sort(key=lambda b:b['review_priority']=='uncertain')
            camera=self.camera(key,idx,entry['stamp_ns'],msg.header.frame_id,stem)
            if camera.get('overlay_available'):
                for box in boxes:
                    try:
                        line,meta=label_line(box,np.array(camera['transform']),np.array(camera['projection']),camera['size'])
                        box['image_bbox']=list(map(float,line.split()[4:8])) if meta['image_visible'] else None
                    except ValueError:
                        box['image_bbox']=None
                if self.detector:
                    detections=self.detector(root/'images'/f'{stem}.jpg')
                    camera['detections']=detections
                    from .vision import attach_evidence
                    attach_evidence(boxes,detections)
            np.savez_compressed(root/'points'/f'{stem}.npz',points=p)
            result=dict(frame=stem,source_index=number,source_mcap=str(source),sensor_frame=msg.header.frame_id,
                        log_time_ns=entry['log_ns'],sensor_time_ns=entry['stamp_ns'],fields=names,stats=stats,objects=boxes,
                        review_complete=False,camera=camera,processing_seconds=round(time.monotonic()-started,3),
                        tracking_note='Independent random-access proposal; no temporal track assigned')
            write_json(proposal,result)
            return result

    def camera(self,key,idx,stamp,sensor_frame,stem):
        tolerance=int(self.cfg.get('max_image_delta_ms',100)*1e6)
        entry=nearest(idx['images'],stamp,tolerance)
        if entry is None:return dict(available=False,reason='No image within synchronization tolerance')
        info_entry=nearest(idx['infos'],entry['stamp_ns'],tolerance)
        if info_entry is None:return dict(available=False,reason='No synchronized CameraInfo')
        source=self.sources[key];msg=decode_at(source,IMAGE,entry);info=decode_at(source,INFO,info_entry)
        if msg.header.frame_id!=info.header.frame_id or (msg.width,msg.height)!=(info.width,info.height):
            return dict(available=False,reason='Image/CameraInfo frame or dimensions mismatch')
        image=Image.open(io.BytesIO(image_png(msg)))
        image.save(self.root(key)/'images'/f'{stem}.jpg',quality=90)
        # Build the small static TF graph once per selected recording, not at startup.
        transform_path=self.root(key)/'camera_transform.json'
        if transform_path.exists():
            saved=json.loads(transform_path.read_text())
            transform=np.array(saved['matrix']) if saved['sensor']==sensor_frame and saved['camera']==info.header.frame_id else None
        else:transform=None
        if transform is None:
            poses=PoseBuffer(source,info.header.frame_id.lstrip('/'))
            # Camera/LiDAR extrinsics must be static to cache across arbitrary frames.
            poses.dynamic={};poses.graph.clear()
            for parent,child in poses.static:
                poses.graph[child].append((parent,(parent,child),False));poses.graph[parent].append((child,(parent,child),True))
            transform=poses.lookup(sensor_frame,stamp)
            if transform is not None:write_json(transform_path,dict(sensor=sensor_frame,camera=info.header.frame_id,matrix=transform.tolist()))
        result=dict(available=True,stamp_ns=entry['stamp_ns'],delta_ms=(entry['stamp_ns']-stamp)/1e6,size=[msg.width,msg.height],projection=np.array(info.p).reshape(3,4).tolist())
        if transform is None:
            result['overlay_available']=False;result['reason']='No static LiDAR-camera transform';return result
        rect=np.eye(4);rect[:3,:3]=np.array(info.r).reshape(3,3)
        result.update(overlay_available=True,transform=(rect@transform@np.linalg.inv(np.array(self.cfg['sensor_to_processing']))).tolist())
        return result
