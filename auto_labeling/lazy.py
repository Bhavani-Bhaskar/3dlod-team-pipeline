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
from .preprocessing import (recording_key, source_identity, topic_inventory,
                            validate_selection, prepare_recording)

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
        self.include_names=None if include_names is None else [Path(name).name for name in include_names]
        # Startup checks names and MCAP footers only: no sensor payload decoding.
        discovered=[p for p in self._discover_sources() if not excluded(p)]
        if include_names is not None:
            requested=self.include_names
            available={}
            for path in discovered:available.setdefault(path.name,path)
            missing=[name for name in requested if name not in available]
            if missing:raise FileNotFoundError('Assigned MCAP files not found in data folder: '+', '.join(missing))
            paths=[available[name] for name in requested]
        else:paths=discovered
        self.sources={self._key_for(p):p for p in paths}
        self.inventories={};self.discovery_errors={}
        # Every server start checks the MCAP summaries. This is footer-only and
        # never decodes LiDAR/image payloads or creates duplicate frame files.
        for key,path in self.sources.items():
            try:self.inventories[key]=topic_inventory(path)
            except Exception as error:self.discovery_errors[key]=str(error)

    def _discover_sources(self):
        """Return root MCAPs and MCAPs directly inside each dataset folder.

        Root files remain supported for existing installations. Dataset folders
        are deliberately one level deep so a folder name maps unambiguously to
        the workspace card shown in the browser.
        """
        paths=list(self.directory.glob('*.mcap'))
        for folder in sorted((p for p in self.directory.iterdir() if p.is_dir() and not p.name.startswith('.')),key=lambda p:p.name.lower()):
            paths.extend(folder.glob('*.mcap'))
        return sorted(paths,key=lambda p:(p.parent != self.directory,p.parent.name.lower(),p.name.lower()))

    def _key_for(self,path):
        if path.parent == self.directory:
            return recording_key(path)
        # Keep direct-root IDs compatible with existing caches while making
        # duplicate filenames in different dataset folders independent.
        relative=path.relative_to(self.directory).as_posix()
        return hashlib.sha256(relative.encode()).hexdigest()[:16]

    def dataset_names(self):
        """Original names of dataset folders, plus a legacy root bucket."""
        folders=[p.name for p in sorted((p for p in self.directory.iterdir() if p.is_dir() and not p.name.startswith('.')),key=lambda p:p.name.lower())]
        if any(p.parent == self.directory for p in self.sources.values()):
            folders.insert(0,self.directory.name)
        return folders

    def dataset_for(self,key):
        path=self.sources[key]
        return path.parent.name if path.parent != self.directory else self.directory.name

    def dataset_summary(self):
        summaries={name:{'name':name,'recordings':0,'topic_state':self.dataset_topics(name)['state']} for name in self.dataset_names()}
        for key,path in self.sources.items():
            name=self.dataset_for(key)
            summaries.setdefault(name,{'name':name,'recordings':0,'topic_state':'needs_topics'})['recordings']+=1
        return [summaries[name] for name in summaries]

    def _dataset_config_path(self,name):
        key=hashlib.sha256(name.encode()).hexdigest()[:24]
        return self.cache/'datasets'/f'{key}.json'

    def _dataset_keys(self,name):
        return [key for key in self.sources if self.dataset_for(key)==name]

    def _topic(self,items,schema,preferred=()):
        by_name={item['topic']:item for item in items if item['schema']==schema and item['encoding']=='cdr'}
        for topic in preferred:
            if topic in by_name:return topic
        return next(iter(by_name),None)

    def dataset_topics(self,name):
        """Aggregate ROS topics for one folder and return its saved preference."""
        keys=self._dataset_keys(name)
        merged={}
        for key in keys:
            for item in self.inventories.get(key,[]):
                current=merged.setdefault(item['topic'],dict(item));current['messages']=current.get('messages',0)+item.get('messages',0)
        config_path=self._dataset_config_path(name)
        selected=json.loads(config_path.read_text()) if config_path.exists() else None
        state='configured' if selected else ('empty' if not keys else 'needs_topics')
        return {'name':name,'state':state,'recordings':len(keys),'topics':sorted(merged.values(),key=lambda item:item['topic']),
                'selected_topics':(selected or {}).get('topics')}

    def configure_dataset(self,name,selection):
        """Save folder-level choices and create safe per-recording selections."""
        keys=self._dataset_keys(name)
        if not keys:raise ValueError('This dataset folder contains no readable MCAP recordings')
        if not isinstance(selection,dict) or not isinstance(selection.get('lidar'),str) or not selection['lidar']:
            raise ValueError('Select a LiDAR point cloud topic')
        image=selection.get('image') or None
        all_selected={'lidar':selection['lidar']}
        if image:all_selected['image']=image
        prepared=[]
        for key in keys:
            inventory=self.inventories.get(key,[])
            by_name={item['topic']:item for item in inventory}
            try:
                if all_selected['lidar'] not in by_name:raise ValueError(f'LiDAR topic {all_selected["lidar"]} is not present in {self.sources[key].name}')
                if by_name[all_selected['lidar']]['schema']!='sensor_msgs/msg/PointCloud2':raise ValueError(f'{all_selected["lidar"]} is not a LiDAR PointCloud2 topic')
                if image and (image not in by_name or by_name[image]['schema']!='sensor_msgs/msg/Image'):
                    raise ValueError(f'Image topic {image} is not present in {self.sources[key].name}')
            except KeyError:
                raise ValueError(f'Topic inventory is unavailable for {self.sources[key].name}')
            selected=dict(all_selected)
            if image:
                prefix=image.rsplit('/',1)[0] if '/' in image else ''
                info=self._topic(inventory,'sensor_msgs/msg/CameraInfo',((prefix+'/camera_info') if prefix else '', '/zed2i/zed_node/left/camera_info'))
                if info:selected['camera_info']=info
            tf=self._topic(inventory,'tf2_msgs/msg/TFMessage',('/tf',))
            tf_static=self._topic(inventory,'tf2_msgs/msg/TFMessage',('/tf_static',))
            if tf and tf_static and tf!=tf_static:
                selected.update(tf=tf,tf_static=tf_static)
            selected=validate_selection(inventory,selected)
            with self.lock(key):
                state=self.preparation_state(key)
                if state['state'] in ('ready','processing','indexing'):
                    raise ValueError('This dataset already has prepared frames; create a new dataset folder to change topics safely')
            prepared.append((key,selected))
        for key,selected in prepared:
            with self.lock(key):
                root=self.root(key);root.mkdir(parents=True,exist_ok=True)
                identity=source_identity(self.sources[key])
                write_json(root/'topic_selection.json',{'identity':identity,'topics':selected})
                write_json(root/'preparation_status.json',{'state':'queued','identity':identity,'topics':selected,'processed':0,'skipped':0})
        config_path=self._dataset_config_path(name);config_path.parent.mkdir(parents=True,exist_ok=True)
        write_json(config_path,{'name':name,'topics':all_selected,'updated_at':time.time()})
        return {'name':name,'topics':all_selected,'recordings':len(keys)}

    def rescan(self):
        """Discover files added while the server is running without changing existing IDs."""
        discovered=[p for p in self._discover_sources() if not excluded(p)]
        if self.include_names is not None:
            available={}
            for path in discovered:available.setdefault(path.name,path)
            paths=[available[name] for name in self.include_names if name in available]
        else:paths=discovered
        added=[]
        for path in paths:
            key=self._key_for(path)
            if key in self.sources:continue
            try:inventory,error=topic_inventory(path),None
            except Exception as exc:inventory,error=[],str(exc)
            with self.guard:
                if key in self.sources:continue
                self.sources[key]=path;self.inventories[key]=inventory
                if error:self.discovery_errors[key]=error
                added.append(key)
        return added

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
            manifest=self.root(key)/'manifest.json'
            if manifest.exists():total=len(json.loads(manifest.read_text()).get('frames',[]))
            elif index.exists():
                indexed=json.loads(index.read_text());total=len(indexed.get('cloud',indexed.get('frames',[])))
            else:
                candidates=[item['messages'] for item in self.inventories.get(key,[]) if item['schema']=='sensor_msgs/msg/PointCloud2']
                total=candidates[0] if len(candidates)==1 else None
            self.counts[key]=(identity,total)
            return total

    def identity(self,key):
        p=self.sources[key];s=p.stat()
        return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,config=self.cfg,detector=bool(self.detector))

    def preparation_state(self,key):
        root=self.root(key);source=self.sources[key]
        manifest_path=root/'manifest.json'
        if manifest_path.exists():
            manifest=json.loads(manifest_path.read_text())
            if manifest.get('frames') and manifest.get('version',0)<3:
                return {'state':'ready','legacy':True,'processed':len(manifest['frames'])}
            if manifest.get('state')=='complete':
                if manifest.get('source_identity')!=source_identity(source):
                    return {'state':'source_changed','error':'MCAP file changed after preparation; existing reviews are protected'}
                return {'state':'ready','processed':len(manifest.get('frames',[])),
                        'skipped':manifest.get('skipped_frames',0)}
        if key in self.discovery_errors:
            return {'state':'invalid_mcap','error':self.discovery_errors[key]}
        selection_path=root/'topic_selection.json'
        if not selection_path.exists():return {'state':'needs_topics'}
        selection=json.loads(selection_path.read_text())
        if selection.get('identity')!=source_identity(source):
            return {'state':'source_changed','error':'MCAP file changed after topic selection; existing data was not overwritten'}
        status_path=root/'preparation_status.json'
        if status_path.exists():return json.loads(status_path.read_text())
        return {'state':'queued','topics':selection['topics']}

    def describe(self,key):
        source=self.sources[key];state=self.preparation_state(key)
        selection_path=self.root(key)/'topic_selection.json'
        selected=json.loads(selection_path.read_text()).get('topics') if selection_path.exists() else None
        # preparation_status.json intentionally repeats the source identity and
        # selected topics. Do not expand those fields over the recording
        # description: Python raises TypeError for duplicate keyword names,
        # which used to turn a successful topic save into a 400 on the next
        # status request.
        detail=dict(id=key,name=source.name,bytes=source.stat().st_size,
                    identity=source_identity(source),topics=self.inventories.get(key,[]),
                    selected_topics=selected)
        detail.update({name:value for name,value in state.items()
                       if name not in ('identity','topics')})
        return detail

    def configure(self,key,selection):
        with self.lock(key):
            state=self.preparation_state(key)
            if state['state']=='ready':raise ValueError('Recording is already prepared; topic selection is locked')
            if state['state']=='source_changed':raise ValueError(state['error'])
            topics=validate_selection(self.inventories.get(key,[]),selection)
            root=self.root(key);root.mkdir(parents=True,exist_ok=True)
            write_json(root/'topic_selection.json',{'identity':source_identity(self.sources[key]),'topics':topics})
            write_json(root/'preparation_status.json',{'state':'queued','identity':source_identity(self.sources[key]),'topics':topics,'processed':0,'skipped':0})
            return topics

    def prepare(self,key):
        with self.lock(key):
            selection_path=self.root(key)/'topic_selection.json'
            if not selection_path.exists():raise ValueError('Select topics before preparing this recording')
            selected=json.loads(selection_path.read_text())
            return prepare_recording(self.root(key),self.sources[key],self.cfg,selected['topics'],self.detector)

    def configured_pending(self):
        return [key for key in self.sources if (self.root(key)/'topic_selection.json').exists()
                and self.preparation_state(key)['state'] not in ('ready','source_changed')]

    def index(self,key):
        with self.lock(key):
            root=self.root(key);index_path=root/'index.json'
            if index_path.exists():
                result=json.loads(index_path.read_text())
                if 'frames' in result:return result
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
            root=self.root(key);stem=f'{number:06d}';proposal=root/'proposals'/f'{stem}.json'
            if proposal.exists():return json.loads(proposal.read_text())
            idx=self.index(key)
            if 'frames' in idx:raise ValueError('Prepared frame proposal is missing; recording is incomplete')
            if not 0<=number<len(idx['cloud']):raise ValueError('Frame index out of range')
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
