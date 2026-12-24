"""Authenticated on-demand team reviewer. Run one Uvicorn worker per cache."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager
import numpy as np
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,JSONResponse,Response
from .lazy import LazyCatalog,CLOUD,decode_at
from .team_store import TeamStore,Conflict
from .review import validate_review
from .live_export import materialize
from .__main__ import write_json,validate_config
from .geometry import propose,points_inside_box,box_local_coordinates
from .mcap_io import pointcloud_array
from .storage import load_points,image_path
from .tree_structure import DEFAULTS,build_tree_structure,validate_structure_config
from .tree_candidates import TREE_CANDIDATE_DEFAULTS,classify_tree_subtrees,pedestrian_profile,validate_tree_candidate_config
from .workflow_export import preview_export,export_dataset,DEFAULT_CLASSES
from .workflow_augment import augment_training_export
from .workflow_import import LegacyImportIndex
from .workflow_review import review_queue


def create_app(directory,cache,config,detector=None,recordings=None):
    catalog=LazyCatalog(directory,cache,config,detector,recordings)
    store=TeamStore(Path(cache)/'team.sqlite3')
    store.setup_token()
    pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='proposals')
    jobs={};gallery_jobs={};workflow_jobs={};guard=threading.Lock();attempts={}
    @asynccontextmanager
    async def lifespan(app):
        for key in catalog.configured_pending():
            enqueue(f'prepare:{key}',lambda key=key:catalog.prepare(key))
        yield
        pool.shutdown(wait=True,cancel_futures=True)

    app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None,lifespan=lifespan)
    app.state.catalog=catalog;app.state.store=store

    @app.middleware('http')
    async def headers(request,call_next):
        response=await call_next(request)
        response.headers.update({'X-Content-Type-Options':'nosniff','X-Frame-Options':'DENY','Referrer-Policy':'no-referrer',
                                'Cache-Control':'no-store','Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'"})
        return response

    @app.exception_handler(Conflict)
    async def conflict(request,error):return JSONResponse({'detail':str(error)},status_code=409)

    @app.exception_handler(ValueError)
    async def invalid(request,error):return JSONResponse({'detail':str(error)},status_code=400)

    @app.exception_handler(TypeError)
    async def invalid_type(request,error):return JSONResponse({'detail':'Invalid field type'},status_code=400)

    def user(request):
        token=request.headers.get('authorization','').removeprefix('Bearer ') or request.cookies.get('3dlod-session','')
        name=store.user(token)
        if not name:raise HTTPException(401,'Sign in required')
        return name

    def key_ok(key):
        if key not in catalog.sources:raise HTTPException(404,'Recording not found')

    def indexed_count(key):
        index_path=catalog.root(key)/'index.json'
        if not index_path.exists():raise Conflict('Recording is still indexing')
        index=json.loads(index_path.read_text())
        return len(index.get('cloud',index.get('frames',[])))

    def tree_candidate_id(key,frame,box_id):
        return f'{key}.{frame}.{box_id}'

    def tree_candidate_parts(candidate):
        parts=str(candidate).split('.',2)
        if len(parts)!=3 or not re.fullmatch('[a-f0-9]{16}',parts[0]) or not re.fullmatch(r'\d{6}',parts[1]):
            raise HTTPException(400,'Invalid tree exemplar candidate')
        return parts[0],parts[1],parts[2]

    def tree_record(key,frame):
        root=catalog.root(key);proposal=root/'proposals'/f'{frame}.json'
        if not proposal.exists():raise HTTPException(404,'Tree candidate frame not found')
        saved,_=store.read(key,frame)
        return saved or json.loads(proposal.read_text())

    def sensor_relative(center,config):
        matrix=config.get('sensor_to_processing') if isinstance(config,dict) else None
        try:
            transform=np.asarray(matrix,dtype=float).reshape(4,4)
            point=np.linalg.inv(transform)@np.array([*center,1.0])
            return [float(point[0]),float(point[1]),float(point[2])]
        except (TypeError,ValueError,np.linalg.LinAlgError):
            return None

    def tree_metrics(box,record):
        center=[float(v) for v in box.get('center',[0,0,0])]
        dimensions=[float(v) for v in box.get('dimensions',[0,0,0])]
        relative=sensor_relative(center,record.get('config',catalog.cfg))
        plane=(record.get('stats') or {}).get('ground_plane')
        ground_z=None;ground_error=None
        if isinstance(plane,list) and len(plane)==4 and abs(float(plane[2]))>1e-9:
            ground_z=-(float(plane[0])*center[0]+float(plane[1])*center[1]+float(plane[3]))/float(plane[2])
            ground_error=(center[2]-dimensions[2]/2)-ground_z
        return {
            'stored_point_count':int(box.get('num_points',0) or 0),
            'range_m':None if relative is None else round(float(np.hypot(relative[0],relative[1])),3),
            'bearing_deg':None if relative is None else round(float(np.degrees(np.arctan2(relative[1],relative[0]))),2),
            'sensor_xyz':relative,
            'ground_z':None if ground_z is None else round(float(ground_z),4),
            'ground_contact_error_m':None if ground_error is None else round(float(ground_error),4),
            'dimensions_m':[round(v,4) for v in dimensions],
            'yaw_deg':round(float(np.degrees(float(box.get('yaw',0)))),2),
        }

    def tree_candidates():
        audits=store.tree_audits();items=[]
        for key,source in list(catalog.sources.items()):
            proposal_dir=catalog.root(key)/'proposals'
            if not proposal_dir.is_dir():continue
            for proposal in sorted(proposal_dir.glob('*.json')):
                frame=proposal.stem
                if not re.fullmatch(r'\d{6}',frame):continue
                try:record=tree_record(key,frame)
                except (OSError,ValueError,HTTPException):continue
                for box in record.get('objects',[]):
                    if box.get('class')!='Trees' or box.get('status') in ('deleted','rejected'):continue
                    candidate=tree_candidate_id(key,frame,str(box.get('id','')))
                    audit=audits.get(candidate)
                    metrics=tree_metrics(box,record)
                    items.append({
                        'candidate':candidate,'record':key,'frame':frame,'box_id':box.get('id'),
                        'recording':source.name,'dataset':catalog.dataset_for(key),
                        'review_complete':bool(record.get('review_complete')),
                        'status':audit['status'] if audit else 'pending',
                        'reviewer':audit.get('reviewer') if audit else None,
                        'reviewed_at':audit.get('reviewed_at') if audit else None,
                        'box':audit.get('box',box) if audit else box,
                        'metrics':metrics,
                    })
        items.sort(key=lambda item:(item['status']!='pending',item['recording'],item['frame'],str(item['box_id'])))
        return items

    def pedestrian_csv_path():
        roots=[Path(directory).resolve().parents[1],Path(__file__).resolve().parents[2]]
        for root in roots:
            candidate=root/'data_analysis'/'filtered_pedestrian.csv'
            if candidate.exists():return candidate
        return None

    pedestrian_reference_cache={}

    def pedestrian_reference_root():
        roots=[Path(__file__).resolve().parents[1],Path(directory).resolve().parent]
        for root in roots:
            candidate=root/'backups'/'preprocessing-reset-20261219-01'/'team-before-reset'
            if candidate.is_dir() and (candidate/'records').is_dir():return candidate
        return None

    def safe_pedestrian_frames(key):
        """Map current frame IDs to old safe pedestrian boxes by MCAP timestamp."""
        if key in pedestrian_reference_cache:return pedestrian_reference_cache[key]
        result={};safe_root=pedestrian_reference_root();current_root=catalog.root(key)
        safe_record=safe_root/'records'/key if safe_root else None
        safe_index=safe_record/'index.json' if safe_record else None
        current_index=current_root/'index.json'
        if not safe_index or not safe_index.exists() or not current_index.exists():
            pedestrian_reference_cache[key]=result;return result
        try:
            old=json.loads(safe_index.read_text());current=json.loads(current_index.read_text())
            safe_name=(old.get('identity') or {}).get('name')
            if safe_name and safe_name!=catalog.sources[key].name:
                pedestrian_reference_cache[key]=result;return result
            old_by_time={int(item.get('log_ns')):position for position,item in enumerate(old.get('cloud',[]))
                         if item.get('log_ns') is not None}
            current_entries=current.get('frames') or current.get('cloud') or []
            for entry in current_entries:
                timestamp=entry.get('log_time_ns',entry.get('log_ns'))
                if timestamp is None or int(timestamp) not in old_by_time:continue
                old_position=old_by_time[int(timestamp)]
                old_frame=f'{old_position:06d}'
                proposal=safe_record/'proposals'/f'{old_frame}.json'
                if not proposal.exists():continue
                record=json.loads(proposal.read_text())
                boxes=[box for box in record.get('objects',[])
                       if box.get('class')=='Pedestrian' and box.get('status') not in ('deleted','rejected')]
                frame=str(entry.get('frame',entry.get('ordinal',0))).zfill(6)
                result[frame]=boxes
        except (OSError,TypeError,ValueError,KeyError):
            result={}
        pedestrian_reference_cache[key]=result
        return result

    def pedestrian_reference_status(key,frame):
        safe_root=pedestrian_reference_root();boxes=safe_pedestrian_frames(key).get(frame,[])
        return {'available':bool(safe_root),'count':len(boxes),
                'source':'temporary safe pedestrian preparation' if safe_root else None}

    legacy_import_index=None

    @app.get('/api/workflow/imports/{key}/{number}')
    def workflow_frame_imports(key:str,number:int,request:Request):
        user(request);key_ok(key)
        if not 0<=number<indexed_count(key):raise ValueError('Invalid frame')
        nonlocal legacy_import_index
        if legacy_import_index is None:
            tree_csv=Path(__file__).resolve().parents[1]/'accepted_tree_dataset_all_frames_all_mcaps.csv'
            legacy_import_index=LegacyImportIndex(pedestrian_csv_path(),tree_csv,pedestrian_reference_root())
        suggestions=legacy_import_index.frame(catalog,key,f'{number:06d}')
        return {'record':key,'frame':f'{number:06d}','suggestions':suggestions,
                'pedestrians':sum(s['class']=='Pedestrian' for s in suggestions),
                'trees':sum(s['class']=='Trees' for s in suggestions)}

    def gallery_recordings():
        catalog.rescan();items=[]
        for key,source in sorted(catalog.sources.items(),key=lambda item:item[1].name):
            index_path=catalog.root(key)/'index.json'
            if not index_path.exists():continue
            try:index=json.loads(index_path.read_text())
            except (OSError,ValueError):continue
            entries=index.get('cloud') or index.get('frames') or []
            stem=source.stem.rsplit('_',1)[-1]
            label=f'MCAP{stem}' if stem.isdigit() else source.stem
            items.append({'record':key,'name':source.name,'label':label,
                          'dataset':catalog.dataset_for(key),'frame_count':len(entries)})
        return items

    def gallery_job_path(job_id):
        if not re.fullmatch(r'[a-f0-9]{16}',job_id):raise HTTPException(400,'Invalid gallery job')
        path=Path(cache)/'tree_gallery_jobs'/f'{job_id}.jsonl'
        if not path.exists():raise HTTPException(404,'Gallery job not found')
        return path

    def gallery_status(job_id):
        with guard:status=gallery_jobs.get(job_id)
        if status is None:gallery_job_path(job_id);raise HTTPException(404,'Gallery job status is unavailable')
        return dict(status)

    def run_gallery_job(job_id,structure_cfg,candidate_cfg,include_rejected):
        output_dir=Path(cache)/'tree_gallery_jobs';output_dir.mkdir(parents=True,exist_ok=True)
        path=output_dir/f'{job_id}.jsonl';records=gallery_recordings();total_frames=sum(item['frame_count'] for item in records)
        with guard:gallery_jobs[job_id].update(state='running',total_frames=total_frames,processed_frames=0,candidate_count=0)
        processed=0;count=0;profile=pedestrian_profile(pedestrian_csv_path())
        try:
            with path.open('w') as handle:
                for source in records:
                    key=source['record'];root=catalog.root(key);index=json.loads((root/'index.json').read_text());entries=index.get('cloud') or index.get('frames') or []
                    for number in range(len(entries)):
                        frame=f'{number:06d}'
                        try:cloud=load_points(root,frame)
                        except FileNotFoundError:
                            processed+=1;continue
                        plane=None;proposal_path=root/'proposals'/f'{frame}.json'
                        if proposal_path.exists():
                            try:plane=(json.loads(proposal_path.read_text()).get('stats') or {}).get('ground_plane')
                            except (OSError,ValueError):pass
                        structure=build_tree_structure(cloud[:,:3],plane,structure_cfg)
                        pedestrian_boxes=safe_pedestrian_frames(key).get(frame,[])
                        candidates,_=classify_tree_subtrees(structure,profile,candidate_cfg,pedestrian_boxes)
                        pedestrian_excluded=sum('safe_pedestrian_reference_match' in candidate['reasons'] for candidate in candidates)
                        for candidate in candidates:
                            if not include_rejected and not candidate['accepted']:continue
                            points=np.asarray(candidate.pop('points'),dtype=float)
                            if len(points)>80:points=points[np.linspace(0,len(points)-1,80,dtype=int)]
                            item={'id':f'{key}.{frame}.{candidate["id"]}','record':key,'recording':source['name'],
                                  'dataset':source['dataset'],'frame':frame,'number':number,'cluster':candidate['cluster'],
                                  'accepted':candidate['accepted'],'reasons':candidate['reasons'],'box':candidate['box'],
                                  'metrics':candidate['metrics'],'pedestrian_reference_count':len(pedestrian_boxes),
                                  'pedestrian_excluded':pedestrian_excluded,
                                  'preview_points':[[round(float(v),3) for v in point] for point in points]}
                            handle.write(json.dumps(item,separators=(',',':'))+'\n');count+=1
                        processed+=1
                        if processed%2==0:
                            with guard:gallery_jobs[job_id].update(processed_frames=processed,candidate_count=count)
            with guard:gallery_jobs[job_id].update(state='ready',processed_frames=processed,candidate_count=count)
        except Exception as error:
            with guard:gallery_jobs[job_id].update(state='failed',detail=str(error),processed_frames=processed,candidate_count=count)

    def preview_config(base,requested):
        """Apply only interactive preview controls; never mutate the saved config."""
        if not isinstance(requested,dict):raise ValueError('Preview config must be an object')
        cfg=deepcopy(base)
        scalar=['min_range','max_range','voxel_size','sensor_to_processing','default_class']
        for key in scalar:
            if key in requested:cfg[key]=requested[key]
        for key in ['roi_min','roi_max','ego_min','ego_max']:
            if key in requested:cfg[key]=requested[key]
        for group,keys in {
            'ground':['threshold','iterations','max_tilt_degrees','seed_max_z','min_inliers'],
            'clustering':['eps','range_scale','max_eps','min_samples','min_points'],
            'box':['min_dimensions','max_dimensions'],
            'pedestrian_completion':['enabled','clearance','max_extension','max_height','min_local_ground_points'],
        }.items():
            values=requested.get(group)
            if isinstance(values,dict):
                cfg.setdefault(group,{}).update({key:values[key] for key in keys if key in values})
        try:validate_config(cfg)
        except (KeyError,TypeError,ValueError) as error:raise ValueError(str(error))
        if not 1<=int(cfg['ground']['iterations'])<=2000:raise ValueError('Ground iterations must be between 1 and 2000')
        if not 3<=int(cfg['ground']['min_inliers']):raise ValueError('Ground inliers must be at least 3')
        if not 1<=int(cfg['clustering']['min_samples']) or not 1<=int(cfg['clustering']['min_points']):raise ValueError('Cluster minimums must be positive')
        def number(path,value,low=None,high=None,integer=False):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
                raise ValueError(f'{path} must be a finite number')
            if integer and int(value)!=value:raise ValueError(f'{path} must be a whole number')
            if low is not None and value<low:raise ValueError(f'{path} must be at least {low}')
            if high is not None and value>high:raise ValueError(f'{path} must be at most {high}')
        number('min_range',cfg['min_range'],0,100)
        number('max_range',cfg['max_range'],.1,300)
        number('voxel_size',cfg['voxel_size'],.01,2)
        if cfg['max_range']<=cfg['min_range']:raise ValueError('max_range must be greater than min_range')
        for path,value in [('ground.threshold',cfg['ground']['threshold']),('ground.seed_max_z',cfg['ground']['seed_max_z'])]:number(path,value,-100,100)
        number('ground.iterations',cfg['ground']['iterations'],1,2000,True)
        number('ground.max_tilt_degrees',cfg['ground']['max_tilt_degrees'],0,89)
        number('ground.min_inliers',cfg['ground']['min_inliers'],3,1_000_000,True)
        number('clustering.eps',cfg['clustering']['eps'],.001,10)
        number('clustering.range_scale',cfg['clustering']['range_scale'],0,1)
        number('clustering.max_eps',cfg['clustering']['max_eps'],.001,20)
        if cfg['clustering']['max_eps']<cfg['clustering']['eps']:raise ValueError('clustering.max_eps must be at least clustering.eps')
        number('clustering.min_samples',cfg['clustering']['min_samples'],1,1000,True)
        number('clustering.min_points',cfg['clustering']['min_points'],1,1_000_000,True)
        for path,value in [('pedestrian_completion.clearance',cfg['pedestrian_completion']['clearance']),('pedestrian_completion.max_extension',cfg['pedestrian_completion']['max_extension'])]:number(path,value,0,10)
        number('pedestrian_completion.max_height',cfg['pedestrian_completion']['max_height'],.1,20)
        number('pedestrian_completion.min_local_ground_points',cfg['pedestrian_completion']['min_local_ground_points'],0,1_000_000,True)
        for path,value in [('roi_min',cfg['roi_min']),('roi_max',cfg['roi_max'])]:
            if not isinstance(value,list) or len(value)!=3:raise ValueError(f'{path} must contain three values')
            for item in value:number(path,item,-1000,1000)
        if cfg.get('ego_min') is not None or cfg.get('ego_max') is not None:
            for path,value in [('ego_min',cfg['ego_min']),('ego_max',cfg['ego_max'])]:
                if not isinstance(value,list) or len(value)!=3:raise ValueError(f'{path} must contain three values or both be null')
                for item in value:number(path,item,-1000,1000)
        for path,value in [('box.min_dimensions',cfg['box']['min_dimensions']),('box.max_dimensions',cfg['box']['max_dimensions'])]:
            if not isinstance(value,list) or len(value)!=3:raise ValueError(f'{path} must contain [length,width,height]')
            for item in value:number(path,item,0,100)
        if any(a>=b for a,b in zip(cfg['box']['min_dimensions'],cfg['box']['max_dimensions'])):raise ValueError('box minimum dimensions must be smaller than maximum dimensions')
        return cfg

    async def payload(request):
        if request.headers.get('content-type','').split(';')[0]!='application/json':raise HTTPException(415,'Use JSON')
        data=bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data)>2_000_000:raise HTTPException(413,'Request too large')
        result=json.loads(data)
        if not isinstance(result,dict):raise ValueError('Expected JSON object')
        return result

    def enqueue(job,fn):
        with guard:
            if job not in jobs or (jobs[job].done() and jobs[job].exception() is not None):
                pending=sum(not j.done() for j in jobs.values())
                if pending>=16:raise HTTPException(429,'Processing queue is full; try again shortly')
                # Completed frame results are on disk, not retained indefinitely in RAM.
                for name in list(jobs):
                    if jobs[name].done() and (jobs[name].exception() is None or len(jobs)>128):del jobs[name]
                jobs[job]=pool.submit(lambda:(fn(),None)[1])

    def status(job,ready):
        with guard:future=jobs.get(job)
        if future and future.done() and future.exception():return {'state':'failed','detail':str(future.exception())}
        if ready():return {'state':'ready'}
        return {'state':'processing' if future else 'not_started'}

    @app.get('/')
    def home():return FileResponse(Path(__file__).with_name('team.html'))

    @app.get('/team.js')
    def script():return FileResponse(Path(__file__).with_name('team.js'),media_type='application/javascript')

    @app.get('/workflow.js')
    def workflow_script():return FileResponse(Path(__file__).with_name('workflow.js'),media_type='application/javascript')

    @app.get('/workflow.css')
    def workflow_style():return FileResponse(Path(__file__).with_name('workflow.css'),media_type='text/css')

    @app.get('/tree-audit')
    def tree_audit_page(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('tree_audit.html'))

    @app.get('/tree-audit.js')
    def tree_audit_script(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('tree_audit.js'),media_type='application/javascript')

    @app.get('/tree-structure')
    def tree_structure_page(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('tree_structure.html'))

    @app.get('/tree-structure.js')
    def tree_structure_script(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('tree_structure.js'),media_type='application/javascript')

    @app.get('/tree-gallery')
    def tree_gallery_page(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('tree_gallery.html'))

    @app.get('/tree-gallery.js')
    def tree_gallery_script(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('tree_gallery.js'),media_type='application/javascript')

    @app.get('/api/tree-audit/candidates')
    def tree_audit_candidates(request:Request):
        user(request)
        items=tree_candidates()
        return {'candidates':items,'summary':{
            'total':len(items),
            'pending':sum(item['status']=='pending' for item in items),
            'approved':sum(item['status']=='approved' for item in items),
            'rejected':sum(item['status']=='rejected' for item in items),
        }}

    @app.get('/api/tree-audit/candidates/{candidate}')
    def tree_audit_candidate(candidate:str,request:Request):
        user(request);key,frame,box_id=tree_candidate_parts(candidate)
        key_ok(key);record=tree_record(key,frame)
        box=next((item for item in record.get('objects',[]) if str(item.get('id'))==box_id and item.get('class')=='Trees'),None)
        if box is None:raise HTTPException(404,'Tree candidate not found')
        root=catalog.root(key)
        try:cloud=load_points(root,frame)
        except FileNotFoundError:raise HTTPException(409,'Prepared point cloud is not available for this frame')
        xyz=np.asarray(cloud[:,:3],dtype=np.float32)
        inside=points_inside_box(xyz,box,margin=0.02)
        crop=xyz[inside]
        # Keep the context useful without making the audit page download an entire scan repeatedly.
        finite=xyz[np.isfinite(xyz).all(axis=1)]
        if len(finite)>7000:
            picks=np.linspace(0,len(finite)-1,7000,dtype=int);context=finite[picks]
        else:context=finite
        local=box_local_coordinates(crop,box) if len(crop) else np.empty((0,3),dtype=float)
        span=(local.max(axis=0)-local.min(axis=0)).tolist() if len(local) else [0,0,0]
        metrics=tree_metrics(box,record)
        metrics.update({
            'actual_point_count':int(len(crop)),
            'local_span_m':[round(float(v),4) for v in span],
            'point_fill_ratio':round(float(len(crop)/max(1,np.prod(np.maximum(span,1e-6)))),5),
            'inside_box_ratio':round(float(len(crop)/max(1,len(xyz))),5),
        })
        audit=store.tree_audits().get(candidate)
        return {
            'candidate':candidate,'record':key,'frame':frame,'box_id':box_id,
            'recording':catalog.sources[key].name,'dataset':catalog.dataset_for(key),
            'status':audit['status'] if audit else 'pending','reviewer':audit.get('reviewer') if audit else None,
            'reviewed_at':audit.get('reviewed_at') if audit else None,'note':audit.get('note','') if audit else '',
            'box':audit.get('box',box) if audit else box,'metrics':metrics,
            'context_points':context.astype(float).tolist(),'box_points':crop.astype(float).tolist(),
            'review_complete':bool(record.get('review_complete')),
        }

    @app.post('/api/tree-audit/candidates/{candidate}')
    async def save_tree_audit(candidate:str,request:Request):
        reviewer=user(request);key,frame,box_id=tree_candidate_parts(candidate);key_ok(key)
        data=await payload(request);status=data.get('status')
        if status not in ('approved','rejected','pending'):
            raise ValueError('Choose approved, rejected or pending')
        record=tree_record(key,frame)
        box=next((item for item in record.get('objects',[]) if str(item.get('id'))==box_id and item.get('class')=='Trees'),None)
        if box is None:raise HTTPException(404,'Tree candidate not found')
        if status=='approved' and (not record.get('review_complete') or box.get('status')!='accepted'):
            raise ValueError('Finish the frame review and explicitly accept this Trees box before approving it as an augmentation exemplar')
        # Audit notes can be changed independently, but an approved exemplar must
        # use the exact box that was accepted in the completed frame review.
        edited={**box,**(data.get('box',{}) if isinstance(data.get('box',{}),dict) else {})}
        if not isinstance(edited,dict):raise ValueError('Audit box must be an object')
        for field in ('center','dimensions'):
            if not isinstance(edited.get(field),list) or len(edited[field])!=3 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in edited[field]):
                raise ValueError(f'Audit box {field} must contain three finite numbers')
        if not isinstance(edited.get('yaw'),(int,float)) or not math.isfinite(edited['yaw']):
            raise ValueError('Audit box yaw must be a finite number')
        if any(float(v)<=0 for v in edited['dimensions']):raise ValueError('Audit box dimensions must be positive')
        if status=='approved' and any(edited.get(field)!=box.get(field)
                                      for field in ('center','dimensions','yaw')):
            raise ValueError('Save the corrected Trees box in frame review first, then approve the matching exemplar')
        metrics=tree_metrics(edited,record)
        result=store.save_tree_audit(candidate,key,frame,box_id,status,reviewer,edited,metrics,data.get('note',''))
        return {'ok':True,**result,'box':edited,'metrics':metrics}

    @app.get('/team-progress')
    def progress_page(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('progress.html'))

    @app.get('/progress.js')
    def progress_script(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('progress.js'),media_type='application/javascript')

    @app.get('/create-users')
    def create_users_page(request:Request):
        admin(request);return FileResponse(Path(__file__).with_name('create_users.html'))

    @app.get('/create-users.js')
    def create_users_script(request:Request):
        admin(request);return FileResponse(Path(__file__).with_name('create_users.js'),media_type='application/javascript')

    @app.post('/api/login')
    async def login(request:Request):
        data=await payload(request);name=data.get('username','');password=data.get('password','')
        if not isinstance(name,str) or not isinstance(password,str) or len(name)>60 or len(password)>512:raise HTTPException(400,'Invalid credentials')
        peer=request.client.host if request.client else 'unknown'
        with guard:
            now=time.monotonic()
            for k in list(attempts):
                if now-attempts[k][0]>60:del attempts[k]
            count=attempts.get(peer,(now,0));attempts[peer]=(count[0],count[1]+1)
            if count[1]>=12:raise HTTPException(429,'Too many login attempts; wait one minute')
        # Offload deliberately expensive password hashing from the event loop.
        from starlette.concurrency import run_in_threadpool
        token=await run_in_threadpool(store.login,name,password)
        if token is None:raise HTTPException(401,'Incorrect username or password')
        response=JSONResponse(dict(token=token,username=name,admin=store.is_admin(name)))
        response.set_cookie('3dlod-session',token,httponly=True,samesite='strict',max_age=86400)
        return response

    @app.post('/api/register')
    async def register(request:Request):
        data=await payload(request);name=data.get('username','');password=data.get('password','')
        if not isinstance(name,str) or not isinstance(password,str) or len(name)>60 or len(password)>512:raise HTTPException(400,'Invalid registration details')
        from starlette.concurrency import run_in_threadpool
        await run_in_threadpool(store.add_user,name,password,'reviewer',True)
        return {'ok':True,'message':'Account created. You can now sign in.'}

    @app.post('/api/logout')
    def logout(request:Request):
        user(request);store.logout(request.headers['authorization'].removeprefix('Bearer '));response=JSONResponse({'ok':True});response.delete_cookie('3dlod-session');return response

    def admin(request):
        name=user(request)
        if not store.is_admin(name):raise HTTPException(403,'Administrator required')
        return name

    @app.get('/admin')
    def admin_page(request:Request):
        admin(request);return FileResponse(Path(__file__).with_name('admin.html'))

    @app.get('/admin.js')
    def admin_script(request:Request):
        admin(request);return FileResponse(Path(__file__).with_name('admin.js'),media_type='application/javascript')

    @app.get('/api/admin/recordings')
    def admin_recordings(request:Request):
        admin(request)
        for key in catalog.rescan():
            if (catalog.root(key)/'topic_selection.json').exists():enqueue(f'prepare:{key}',lambda key=key:catalog.prepare(key))
        return {'recordings':[dict(catalog.describe(key),dataset=catalog.dataset_for(key)) for key in list(catalog.sources)]}

    @app.post('/api/admin/recordings/{key}/topics')
    async def configure_recording(key:str,request:Request):
        admin(request);key_ok(key);data=await payload(request)
        catalog.configure(key,data)
        enqueue(f'prepare:{key}',lambda:catalog.prepare(key))
        return {'ok':True}

    @app.get('/api/export/box-dataset')
    def download_box_dataset(request:Request):
        admin(request)
        from .analysis_export import export_box_dataset
        destination=Path(cache)/'exports'/'box_dataset.csv'
        export_box_dataset(cache,destination)
        return FileResponse(destination,media_type='text/csv',filename='box_dataset.csv')

    @app.post('/api/setup')
    async def setup(request:Request):
        data=await payload(request)
        from starlette.concurrency import run_in_threadpool
        await run_in_threadpool(store.bootstrap,data.get('key'),data.get('username'),data.get('password'))
        return {'ok':True}

    @app.get('/api/datasets/{dataset}/topics')
    def dataset_topics(dataset:str,request:Request):
        user(request);catalog.rescan()
        if dataset not in catalog.dataset_names():raise HTTPException(404,'Dataset folder not found')
        detail=catalog.dataset_topics(dataset);states=[catalog.preparation_state(key)['state'] for key in catalog._dataset_keys(dataset)]
        if detail['state']=='configured':
            if any(state=='needs_topics' for state in states):detail['state']='needs_topics'
            elif any(state in ('processing','indexing','queued') for state in states):detail['state']='preparing'
            elif states and all(state=='ready' for state in states):detail['state']='ready'
            elif any(state in ('failed','invalid_mcap','source_changed') for state in states):detail['state']='attention'
        detail['recordings']=[dict(catalog.describe(key),preparation=catalog.preparation_state(key))
                              for key in catalog._dataset_keys(dataset)]
        return detail

    @app.post('/api/datasets/{dataset}/topics')
    async def configure_dataset(dataset:str,request:Request):
        user(request);catalog.rescan()
        if dataset not in catalog.dataset_names():raise HTTPException(404,'Dataset folder not found')
        result=catalog.configure_dataset(dataset,await payload(request))
        for key in catalog._dataset_keys(dataset):enqueue(f'prepare:{key}',lambda key=key:catalog.prepare(key))
        return result

    @app.get('/api/users')
    def users(request:Request):
        admin(request);return {'users':store.users()}

    @app.post('/api/users')
    async def add_user(request:Request):
        actor=admin(request);data=await payload(request)
        action=data.get('action','create');name=data.get('username')
        if action in ('create','reset'):
            from starlette.concurrency import run_in_threadpool
            await run_in_threadpool(store.add_user,name,data.get('password'),'reviewer',action=='create')
        elif action in ('disable','remove'):store.disable(name,actor)
        elif action=='unlock':store.unlock(name)
        else:raise ValueError('Invalid action')
        return {'ok':True}

    @app.post('/api/users/bulk')
    async def bulk_users(request:Request):
        actor=admin(request);data=await payload(request)
        from starlette.concurrency import run_in_threadpool
        names=await run_in_threadpool(store.add_users,data.get('accounts'),actor)
        return {'created':names}

    @app.get('/api/team-progress')
    def team_progress(request:Request):
        user(request);progress=store.member_progress();counts=store.counts();datasets=[]
        for key,path in catalog.sources.items():
            state=catalog.preparation_state(key);total=catalog.frame_count(key) if state['state']=='ready' else state.get('eligible')
            done=counts.get(key,{}).get('reviewed',0)
            datasets.append(dict(id=key,name=path.name,dataset=catalog.dataset_for(key),total=total,completed=done,
                                 pending=None if total is None else max(0,total-done),state=state['state']))
        progress['datasets']=datasets
        return progress

    @app.get('/api/recordings')
    def recordings(request:Request):
        name=user(request)
        for key in catalog.rescan():
            if (catalog.root(key)/'topic_selection.json').exists():enqueue(f'prepare:{key}',lambda key=key:catalog.prepare(key))
        claims=store.claims();counts=store.counts();items=[]
        selected_dataset=request.query_params.get('dataset')
        for k,p in list(catalog.sources.items()):
            if selected_dataset and catalog.dataset_for(k)!=selected_dataset:continue
            preparation=catalog.preparation_state(k)
            total=catalog.frame_count(k) if preparation['state']=='ready' else preparation.get('eligible')
            done=counts.get(k,{}).get('reviewed',0)
            items.append(dict(id=k,name=p.name,dataset=catalog.dataset_for(k),bytes=p.stat().st_size,total=total,reviewed=done,
                remaining=None if total is None else max(0,total-done),active=[v for v in claims.values() if v['record']==k],
                preparation=preparation))
        return dict(username=name,admin=store.is_admin(name),recordings=items)

    @app.get('/api/tree-structure/recordings')
    def tree_structure_recordings(request:Request):
        """List every prepared MCAP recording for the read-only structure experiment."""
        user(request);catalog.rescan();items=[]
        for key,source in sorted(catalog.sources.items(),key=lambda item:item[1].name):
            name=source.name
            if source.suffix.lower()!='.mcap':continue
            match=re.search(r'(?:mcap|_)(\d+)(?:\.mcap)?$',name,re.IGNORECASE)
            root=catalog.root(key);index_path=root/'index.json';manifest_path=root/'manifest.json'
            if not index_path.exists():continue
            try:index=json.loads(index_path.read_text())
            except (OSError,ValueError):continue
            entries=index.get('cloud') or index.get('frames') or []
            manifest={}
            if manifest_path.exists():
                try:manifest=json.loads(manifest_path.read_text())
                except (OSError,ValueError):pass
            frames=[]
            for ordinal,entry in enumerate(entries):
                frame=str(entry.get('frame',f'{ordinal:06d}')) if isinstance(entry,dict) else f'{ordinal:06d}'
                if not re.fullmatch(r'\d{6}',frame):frame=f'{ordinal:06d}'
                frames.append({'number':ordinal,'frame':frame})
            label=f'MCAP{match.group(1)}' if match else Path(name).stem
            items.append({'record':key,'name':name,'label':label,
                          'dataset':catalog.dataset_for(key),'frame_count':len(frames),
                          'frames':frames,'config':manifest.get('config',catalog.cfg)})
        return {'recordings':items,'defaults':dict(DEFAULTS)}

    @app.post('/api/tree-structure/preview')
    async def tree_structure_preview(request:Request):
        """Build an in-memory bottom-up graph for selected prepared frames."""
        user(request);data=await payload(request)
        selections=data.get('selections')
        if not isinstance(selections,list) or not selections:raise ValueError('Select at least one frame')
        if len(selections)>12:raise ValueError('Select at most 12 frames per preview')
        cfg=validate_structure_config(data.get('config'))
        output=[]
        for selection in selections:
            if not isinstance(selection,dict):raise ValueError('Invalid frame selection')
            key=str(selection.get('record',''));key_ok(key)
            frames=selection.get('frames',[])
            if not isinstance(frames,list) or not frames or len(frames)>6:raise ValueError('Choose 1 to 6 frames per recording')
            index_path=catalog.root(key)/'index.json'
            if not index_path.exists():raise Conflict('Recording is still indexing')
            index=json.loads(index_path.read_text());entries=index.get('cloud') or index.get('frames') or []
            for requested in frames:
                try:number=int(requested)
                except (TypeError,ValueError):raise ValueError('Frame numbers must be integers')
                if not 0<=number<len(entries):raise ValueError(f'Invalid frame {number}')
                frame=f'{number:06d}'
                try:cloud=load_points(catalog.root(key),frame)
                except FileNotFoundError:raise HTTPException(409,f'Frame {frame} is not prepared')
                ground_plane=None
                proposal_path=catalog.root(key)/'proposals'/f'{frame}.json'
                if proposal_path.exists():
                    try:ground_plane=(json.loads(proposal_path.read_text()).get('stats') or {}).get('ground_plane')
                    except (OSError,ValueError):pass
                result=build_tree_structure(cloud[:,:3],ground_plane,cfg)
                output.append({'record':key,'recording':catalog.sources[key].name,'dataset':catalog.dataset_for(key),
                               'frame':frame,'number':number,'structure':result})
        return {'config':cfg,'frames':output,'read_only':True}

    @app.get('/api/tree-gallery/recordings')
    def tree_gallery_recordings(request:Request):
        user(request)
        profile=pedestrian_profile(pedestrian_csv_path())
        return {'recordings':gallery_recordings(),'pedestrian_profile':profile,
                'defaults':dict(TREE_CANDIDATE_DEFAULTS),'structure_defaults':dict(DEFAULTS)}

    @app.post('/api/tree-gallery/preview')
    async def tree_gallery_preview(request:Request):
        """Build and filter candidate tree subtrees without writing labels or point files."""
        user(request);data=await payload(request);selections=data.get('selections')
        if not isinstance(selections,list) or not selections:raise ValueError('Select at least one frame')
        if len(selections)>12:raise ValueError('Select at most 12 frames per preview')
        structure_cfg=validate_structure_config(data.get('structure_config'))
        candidate_cfg=validate_tree_candidate_config(data.get('candidate_config'))
        include_rejected=bool(data.get('include_rejected',False));profile=pedestrian_profile(pedestrian_csv_path());output=[]
        for selection in selections:
            if not isinstance(selection,dict):raise ValueError('Invalid frame selection')
            key=str(selection.get('record',''));key_ok(key);frames=selection.get('frames',[])
            if not isinstance(frames,list) or not frames or len(frames)>6:raise ValueError('Choose 1 to 6 frames per recording')
            index_path=catalog.root(key)/'index.json'
            if not index_path.exists():raise Conflict('Recording is still indexing')
            index=json.loads(index_path.read_text());entries=index.get('cloud') or index.get('frames') or []
            for requested in frames:
                try:number=int(requested)
                except (TypeError,ValueError):raise ValueError('Frame numbers must be integers')
                if not 0<=number<len(entries):raise ValueError(f'Invalid frame {number}')
                frame=f'{number:06d}'
                try:cloud=load_points(catalog.root(key),frame)
                except FileNotFoundError:raise HTTPException(409,f'Frame {frame} is not prepared')
                plane=None;proposal_path=catalog.root(key)/'proposals'/f'{frame}.json'
                if proposal_path.exists():
                    try:plane=(json.loads(proposal_path.read_text()).get('stats') or {}).get('ground_plane')
                    except (OSError,ValueError):pass
                structure=build_tree_structure(cloud[:,:3],plane,structure_cfg)
                pedestrian_boxes=safe_pedestrian_frames(key).get(frame,[])
                candidates,_=classify_tree_subtrees(structure,profile,candidate_cfg,pedestrian_boxes)
                pedestrian_excluded=sum('safe_pedestrian_reference_match' in candidate['reasons'] for candidate in candidates)
                visible=[]
                for candidate in candidates:
                    if not include_rejected and not candidate['accepted']:continue
                    points=np.asarray(candidate.pop('points'),dtype=float)
                    if len(points)>1200:points=points[np.linspace(0,len(points)-1,1200,dtype=int)]
                    candidate['points']=points.tolist();visible.append(candidate)
                output.append({'record':key,'recording':catalog.sources[key].name,'dataset':catalog.dataset_for(key),
                               'frame':frame,'number':number,'input_points':int(len(cloud)),
                               'candidate_count':len(candidates),'accepted_count':sum(item['accepted'] for item in candidates),
                               'pedestrian_reference_count':len(pedestrian_boxes),
                               'pedestrian_excluded_count':pedestrian_excluded,
                               'pedestrian_reference':pedestrian_reference_status(key,frame),
                               'candidates':visible})
        return {'config':candidate_cfg,'structure_config':structure_cfg,'pedestrian_profile':profile,
                'frames':output,'include_rejected':include_rejected,'read_only':True}

    @app.post('/api/tree-gallery/build')
    async def tree_gallery_build(request:Request):
        """Queue a complete all-recording/all-frame candidate review index."""
        user(request);data=await payload(request);structure_cfg=validate_structure_config(data.get('structure_config'))
        candidate_cfg=validate_tree_candidate_config(data.get('candidate_config'));include_rejected=bool(data.get('include_rejected',False))
        job_id=secrets.token_hex(8);output_dir=Path(cache)/'tree_gallery_jobs';output_dir.mkdir(parents=True,exist_ok=True)
        (output_dir/f'{job_id}.jsonl').write_text('')
        with guard:gallery_jobs[job_id]={'state':'queued','total_frames':0,'processed_frames':0,'candidate_count':0,'include_rejected':include_rejected}
        pool.submit(run_gallery_job,job_id,structure_cfg,candidate_cfg,include_rejected)
        return {'job_id':job_id,**gallery_status(job_id)}

    @app.get('/api/tree-gallery/jobs/{job_id}')
    def tree_gallery_job(job_id:str,request:Request):
        user(request);return gallery_status(job_id)

    @app.get('/api/tree-gallery/jobs/{job_id}/results')
    def tree_gallery_results(job_id:str,request:Request):
        user(request);status=gallery_status(job_id)
        if status['state'] not in ('ready','failed'):return {'job':status,'items':[],'total':0,'page':1,'page_size':0}
        try:page=max(1,int(request.query_params.get('page','1')));page_size=min(100,max(1,int(request.query_params.get('page_size','60'))))
        except ValueError:raise ValueError('Invalid page')
        wanted_record=request.query_params.get('record');items=[]
        with gallery_job_path(job_id).open() as handle:
            for line in handle:
                if not line.strip():continue
                item=json.loads(line)
                if wanted_record and item['record']!=wanted_record:continue
                items.append(item)
        total=len(items);start=(page-1)*page_size
        return {'job':status,'items':items[start:start+page_size],'total':total,'page':page,'page_size':page_size,'pages':max(1,(total+page_size-1)//page_size)}

    @app.post('/api/tree-gallery/jobs/{job_id}/export')
    async def tree_gallery_export(job_id:str,request:Request):
        user(request);gallery_status(job_id);data=await payload(request);excluded={str(value) for value in data.get('excluded_ids',[]) if isinstance(value,(str,int))}
        output=Path(cache)/'exports';output.mkdir(parents=True,exist_ok=True);destination=output/f'tree_candidates_{job_id}.csv'
        columns=['candidate_id','recording','dataset','frame','cluster','length','width','height','center_x','center_y','center_z','yaw_radians','num_points','ground_contact_error_m','horizontal_span','linearity','vertical_ratio','point_density','accepted','rejection_reasons']
        count=0
        with destination.open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader()
            with gallery_job_path(job_id).open() as source:
                for line in source:
                    if not line.strip():continue
                    item=json.loads(line)
                    if item['id'] in excluded:continue
                    box=item['box'];metrics=item['metrics'];dims=box.get('dimensions',[0,0,0]);center=box.get('center',[0,0,0])
                    writer.writerow({'candidate_id':item['id'],'recording':item['recording'],'dataset':item['dataset'],'frame':item['frame'],'cluster':item['cluster'],
                                     'length':dims[0],'width':dims[1],'height':dims[2],'center_x':center[0],'center_y':center[1],'center_z':center[2],
                                     'yaw_radians':box.get('yaw',0),'num_points':metrics.get('num_points',0),'ground_contact_error_m':metrics.get('ground_contact_error_m',0),
                                     'horizontal_span':metrics.get('horizontal_span',0),'linearity':metrics.get('linearity',0),'vertical_ratio':metrics.get('vertical_ratio',0),
                                     'point_density':metrics.get('point_density',0),'accepted':item.get('accepted',False),'rejection_reasons':';'.join(item.get('reasons',[]))});count+=1
        return FileResponse(destination,media_type='text/csv',filename=destination.name,headers={'X-Tree-Candidate-Count':str(count)})

    @app.get('/api/datasets')
    def datasets(request:Request):
        """Return the manually managed dataset folders without reading sensor payloads."""
        user(request)
        catalog.rescan()
        return {'datasets':catalog.dataset_summary()}

    @app.get('/api/workflow/preview')
    def workflow_preview(request:Request):
        user(request);catalog.rescan()
        dataset=request.query_params.get('dataset','')
        if not dataset:raise ValueError('Choose a dataset first')
        try:buffer_frames=int(request.query_params.get('buffer_frames','20'))
        except ValueError:raise ValueError('Boundary buffer must be an integer')
        summary,_,_=preview_export(catalog,store,dataset,buffer_frames=buffer_frames)
        audits=store.tree_audits()
        summary['approved_tree_exemplars']=sum(a['status']=='approved' for a in audits.values()
            if a['record'] in catalog._dataset_keys(dataset))
        summary['tree_candidates_need_review']=True
        return summary

    @app.get('/api/workflow/review-queue')
    def workflow_review_queue(request:Request):
        user(request);catalog.rescan()
        dataset=request.query_params.get('dataset','')
        try:
            page=int(request.query_params.get('page','1'))
            page_size=int(request.query_params.get('page_size','30'))
        except ValueError:raise ValueError('Invalid review queue page')
        return review_queue(catalog,store,dataset,page,page_size)

    @app.post('/api/workflow/export')
    async def workflow_start_export(request:Request):
        actor=user(request);data=await payload(request);catalog.rescan()
        dataset=data.get('dataset')
        if not isinstance(dataset,str) or dataset not in catalog.dataset_names():
            raise ValueError('Choose a valid dataset')
        split=data.get('split')
        buffer_frames=data.get('buffer_frames',20)
        # Validate the selection before queuing a potentially large copy job.
        preview_export(catalog,store,dataset,split=split,buffer_frames=buffer_frames)
        job_id=secrets.token_hex(8)
        destination=Path(cache)/'exports'/'training'/job_id
        with guard:
            workflow_jobs[job_id]={'state':'queued','actor':actor,'dataset':dataset,
                                   'processed':0,'total':0,'path':None,'error':None}
        def report(done,total):
            with guard:workflow_jobs[job_id].update(processed=done,total=total)
        def run():
            with guard:workflow_jobs[job_id]['state']='running'
            try:
                result=export_dataset(catalog,store,dataset,destination,split=split,
                                      buffer_frames=buffer_frames,classes=DEFAULT_CLASSES,progress=report)
                with guard:workflow_jobs[job_id].update(state='ready',result=result,path=result['path'])
            except Exception as error:
                with guard:workflow_jobs[job_id].update(state='failed',error=str(error))
        pool.submit(run)
        return {'job_id':job_id,'state':'queued'}

    @app.get('/api/workflow/export/{job_id}')
    def workflow_export_status(job_id:str,request:Request):
        user(request)
        with guard:job=workflow_jobs.get(job_id)
        if job is None:raise HTTPException(404,'Export job not found')
        return dict(job)

    @app.get('/api/workflow/exports')
    def workflow_exports(request:Request):
        user(request)
        dataset=request.query_params.get('dataset','')
        items=[]
        for manifest_path in sorted((Path(cache)/'exports'/'training').glob('*/manifest.json'),reverse=True):
            if not re.fullmatch(r'[a-f0-9]{16}',manifest_path.parent.name):continue
            try:manifest=json.loads(manifest_path.read_text())
            except (OSError,ValueError):continue
            if dataset and manifest.get('dataset')!=dataset:continue
            items.append({'id':manifest_path.parent.name,'dataset':manifest.get('dataset'),
                          'frames':len(manifest.get('frames',[])),
                          'approved_exemplars':manifest.get('approved_tree_exemplar_count',0),
                          'created_at':manifest.get('created_at')})
        return {'exports':items[:30]}

    @app.post('/api/workflow/augment')
    async def workflow_start_augmentation(request:Request):
        actor=user(request);data=await payload(request)
        export_id=data.get('export_id')
        if not isinstance(export_id,str) or not re.fullmatch(r'[a-f0-9]{16}',export_id):
            raise ValueError('Choose a versioned training export')
        source=Path(cache)/'exports'/'training'/export_id
        if not (source/'manifest.json').is_file():raise HTTPException(404,'Training export not found')
        config_path=Path(__file__).resolve().parents[2]/'training'/'configs'/'tree_sensor_aware_augmentation.json'
        if not config_path.is_file():raise ValueError('Sensor-aware augmentation configuration is unavailable')
        config=json.loads(config_path.read_text())
        count=data.get('num_trees_per_frame',config.get('num_trees_per_frame',1))
        if type(count) is not int or not 0<=count<=5:raise ValueError('Trees per frame must be an integer from 0 to 5')
        config['num_trees_per_frame']=count
        job_id=secrets.token_hex(8);destination=Path(cache)/'exports'/'augmentations'/job_id
        with guard:workflow_jobs[job_id]={'state':'queued','actor':actor,'dataset':None,
            'source_export':export_id,'processed':0,'total':0,'path':None,'error':None}
        def report(done,total):
            with guard:workflow_jobs[job_id].update(processed=done,total=total)
        def run():
            with guard:workflow_jobs[job_id]['state']='running'
            try:
                result=augment_training_export(source,destination,config=config,progress=report)
                with guard:workflow_jobs[job_id].update(state='ready',result=result,path=result['path'])
            except Exception as error:
                with guard:workflow_jobs[job_id].update(state='failed',error=str(error))
        pool.submit(run)
        return {'job_id':job_id,'state':'queued'}

    @app.get('/api/workflow/augment/{job_id}')
    def workflow_augmentation_status(job_id:str,request:Request):
        user(request)
        with guard:job=workflow_jobs.get(job_id)
        if job is None or 'source_export' not in job:raise HTTPException(404,'Augmentation job not found')
        return dict(job)

    @app.post('/api/recordings/{key}/open')
    def open_recording(key:str,request:Request):
        user(request);key_ok(key);state=catalog.preparation_state(key)
        if state['state']!='ready':raise Conflict('Recording is not ready; an administrator must select topics and finish preparation')
        enqueue(f'index:{key}',lambda:catalog.index(key));return {'ok':True}

    @app.post('/api/recordings/{key}/frames/{number}/claim')
    def claim(key:str,number:int,request:Request):
        name=user(request);key_ok(key)
        if not 0<=number<indexed_count(key):raise ValueError('Invalid frame')
        frame=f'{number:06d}';lease=store.claim(key,name,frame,request.headers.get('x-claim',''))
        _,applied=store.apply_pending_carries(key,frame,name,lease['token'])
        return dict(lease,propagation_applied=applied)

    @app.post('/api/recordings/{key}/heartbeat')
    def heartbeat(key:str,request:Request):
        name=user(request);key_ok(key);store.lease(key,name,request.headers.get('x-claim',''));return {'ok':True}

    @app.post('/api/recordings/{key}/release')
    def release(key:str,request:Request):
        name=user(request);key_ok(key);store.lease(key,name,request.headers.get('x-claim',''),True);return {'ok':True}

    @app.get('/api/recordings/{key}')
    def recording(key:str,request:Request):
        user(request);key_ok(key);root=catalog.root(key)
        state=status(f'index:{key}',lambda:(root/'index.json').exists())
        if state['state']=='ready':
            manifest=json.loads((root/'manifest.json').read_text());progress=store.progress(key)
            claims=store.claims(key)
            state.update(name=catalog.sources[key].name,frames=[dict(f,claim=claims.get(key+':'+f['frame']),review_complete=progress.get(f['frame'],False)) for f in manifest['frames']],config=manifest.get('config',catalog.cfg))
        return state

    @app.get('/api/recordings/{key}/parameters')
    def recording_parameters(key:str,request:Request):
        """Expose the effective preparation config for a safe, read-only preview."""
        user(request);key_ok(key)
        state=catalog.preparation_state(key)
        if state['state']!='ready':raise Conflict('Recording is not ready')
        root=catalog.root(key);manifest=json.loads((root/'manifest.json').read_text())
        index=json.loads((root/'index.json').read_text())
        return {'recording':catalog.sources[key].name,
                'config':manifest.get('config',catalog.cfg),
                'frame_count':len(index.get('cloud',index.get('frames',[])))}

    @app.post('/api/recordings/{key}/frames/{number}/parameter-preview')
    async def parameter_preview(key:str,number:int,request:Request):
        """Run the real proposal pipeline in memory; never write prepared or review data."""
        user(request);key_ok(key);data=await payload(request)
        state=catalog.preparation_state(key)
        if state['state']!='ready':raise Conflict('Recording is not ready')
        root=catalog.root(key);manifest=json.loads((root/'manifest.json').read_text())
        cfg=preview_config(manifest.get('config',catalog.cfg),data.get('config',data))
        index=json.loads((root/'index.json').read_text())
        entries=index.get('cloud')
        if entries is None:
            entries=[{'log_ns':frame['log_time_ns'],'ordinal':0} for frame in index.get('frames',[])]
        if not 0<=number<len(entries):raise ValueError('Invalid frame')
        msg=decode_at(catalog.sources[key],CLOUD,entries[number])
        raw,_=pointcloud_array(msg)
        _,boxes,stats,debug=propose(raw,cfg,debug=True)
        transform=cfg.get('sensor_to_processing')
        return {'frame':f'{number:06d}','config':cfg,'stats':stats,
                'ground_points':debug['ground_points'].tolist(),
                'object_points':debug['object_points'].tolist(),
                'cluster_points':debug['cluster_points'].tolist(),
                'cluster_labels':debug['cluster_labels'].tolist(),
                'cluster_radii':debug['cluster_radii'].tolist(),
                'cluster_edges':debug['cluster_edges'].tolist(),
                'regions':{'range_min':cfg['min_range'],'range_max':cfg['max_range'],
                           'roi_min':cfg['roi_min'],'roi_max':cfg['roi_max'],
                           'ego_min':cfg.get('ego_min'),'ego_max':cfg.get('ego_max'),
                           'ground_threshold':cfg['ground']['threshold'],
                           'sensor_to_processing':transform},
                'boxes':boxes}

    @app.post('/api/recordings/{key}/frames/{number}/prepare')
    def prepare(key:str,number:int,request:Request):
        name=user(request);key_ok(key);store.lease(key,name,request.headers.get('x-claim',''),frame=f'{number:06d}')
        if number<0 or number>=1_000_000:raise HTTPException(400,'Invalid frame')
        if not (catalog.root(key)/'index.json').exists():raise HTTPException(409,'Recording is still indexing')
        if number>=indexed_count(key):raise HTTPException(400,'Invalid frame')
        enqueue(f'frame:{key}:{number}',lambda:catalog.frame(key,number));return {'queued':True}

    @app.post('/api/recordings/{key}/frames/{number}/prefetch')
    def prefetch(key:str,number:int,request:Request):
        user(request);key_ok(key)
        if not 0<=number<indexed_count(key):raise ValueError('Invalid frame')
        enqueue(f'frame:{key}:{number}',lambda:catalog.frame(key,number))
        return {'queued':True}

    @app.get('/api/recordings/{key}/frames/{number}')
    def frame(key:str,number:int,request:Request):
        user(request);key_ok(key);path=catalog.root(key)/'proposals'/f'{number:06d}.json'
        state=status(f'frame:{key}:{number}',path.exists)
        if state['state']=='ready':
            saved,version=store.read(key,f'{number:06d}')
            record=saved or json.loads(path.read_text())
            if saved is None:
                from .box_carry import apply_carry_actions,carry_manual_boxes
                queued=store.pending_carries(key,f'{number:06d}')
                if queued:record,_=apply_carry_actions(record,queued)
                elif number>0:
                    previous,_=store.read(key,f'{number-1:06d}')
                    record=carry_manual_boxes(record,previous)
            from .geometry import apply_ground_completion
            original={b['id']:b for b in json.loads(path.read_text())['objects']}
            for box in record['objects']:
                before=original.get(box['id'])
                if saved is None or (not record.get('review_complete') and before and all(box.get(k)==before.get(k) for k in ['center','dimensions','yaw'])):
                    apply_ground_completion(box)
            state['record']=dict(record,revision=version)
        return state

    @app.get('/api/recordings/{key}/frames/{number}/points')
    def points(key:str,number:int,request:Request):
        user(request);key_ok(key)
        try:cloud=load_points(catalog.root(key),f'{number:06d}')
        except FileNotFoundError:raise HTTPException(404,'Frame not prepared')
        blob=cloud[:,:3].astype('<f4').tobytes()
        return Response(blob,media_type='application/octet-stream')

    @app.get('/api/recordings/{key}/frames/{number}/image')
    def image(key:str,number:int,request:Request):
        user(request);key_ok(key)
        try:path=image_path(catalog.root(key),f'{number:06d}')
        except FileNotFoundError:raise HTTPException(404,'No synchronized image')
        return FileResponse(path,media_type='image/png' if path.suffix=='.png' else 'image/jpeg')

    @app.post('/api/recordings/{key}/frames/{number}')
    async def save(key:str,number:int,request:Request):
        name=user(request);key_ok(key);data=await payload(request)
        root=catalog.root(key);path=root/'proposals'/f'{number:06d}.json'
        if not path.exists():raise HTTPException(404,'Frame not prepared')
        manifest=json.loads((root/'manifest.json').read_text())
        validated=validate_review(data,json.loads(path.read_text()),manifest.get('config',catalog.cfg)['classes'])
        # Serialize publication within a recording and never report export success prematurely.
        with catalog.lock(key):
            result=store.save(key,f'{number:06d}',name,request.headers.get('x-claim',''),data.get('revision'),validated)
            try:output=materialize(root,Path(cache)/'kitti'/key,result)
            except Exception as error:output=dict(ready=False,reason=str(error))
            propagation={'queued':0,'applied':0,'target':None}
            if result.get('review_complete') and number+1<len(manifest['frames']):
                from .box_carry import carry_actions
                actions=carry_actions(result,f'{number:06d}')
                target=f'{number+1:06d}';change=store.queue_carries(key,f'{number:06d}',target,actions,name)
                propagation.update(queued=change['queued'],applied=change['applied'],target=target)
        return dict(revision=result['revision'],review_complete=result['review_complete'],output=output,propagation=propagation)


    return app


def export_team(cache,key,destination):
    """Snapshot canonical SQLite reviews; don't depend on partially mirrored files."""
    from tempfile import TemporaryDirectory
    import shutil
    from .kitti import export_kitti
    if not re.fullmatch('[a-f0-9]{16}',key):raise ValueError('Invalid recording ID')
    root=Path(cache)/'records'/key;store=TeamStore(Path(cache)/'team.sqlite3')
    with TemporaryDirectory(prefix='3dlod-export-') as temp:
        snapshot=Path(temp);shutil.copy2(root/'manifest.json',snapshot/'manifest.json')
        (snapshot/'proposals').symlink_to((root/'proposals').resolve(),target_is_directory=True)
        if (root/'points').is_dir():
            (snapshot/'points').symlink_to((root/'points').resolve(),target_is_directory=True)
        else:
            (snapshot/'training').mkdir()
            (snapshot/'training'/'velodyne').symlink_to((root/'training'/'velodyne').resolve(),target_is_directory=True)
        (snapshot/'reviews').mkdir()
        for review in store.snapshot(key):write_json(snapshot/'reviews'/f'{review["frame"]}.json',review)
        export_kitti(snapshot,destination)
