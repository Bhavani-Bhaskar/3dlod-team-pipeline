"""Authenticated on-demand team reviewer. Run one Uvicorn worker per cache."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import threading
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,JSONResponse,Response
from .lazy import LazyCatalog
from .team_store import TeamStore,Conflict
from .review import validate_review
from .live_export import materialize
from .__main__ import write_json
from .training_manager import TrainingManager
import numpy as np


def create_app(directory,cache,config,detector=None,recordings=None):
    catalog=LazyCatalog(directory,cache,config,detector,recordings)
    store=TeamStore(Path(cache)/'team.sqlite3')
    training=TrainingManager(cache,Path(__file__).resolve().parents[1])
    store.setup_token()
    pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='proposals')
    jobs={};guard=threading.Lock();attempts={}
    @asynccontextmanager
    async def lifespan(app):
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

    @app.get('/team-progress')
    def progress_page(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('progress.html'))

    @app.get('/progress.js')
    def progress_script(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('progress.js'),media_type='application/javascript')

    @app.get('/create-users')
    def create_users_page(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('create_users.html'))

    @app.get('/create-users.js')
    def create_users_script(request:Request):
        user(request);return FileResponse(Path(__file__).with_name('create_users.js'),media_type='application/javascript')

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

    @app.get('/training')
    def training_page(request:Request):
        admin(request);return FileResponse(Path(__file__).with_name('training.html'))

    @app.get('/training.js')
    def training_script(request:Request):
        admin(request);return FileResponse(Path(__file__).with_name('training.js'),media_type='application/javascript')

    @app.get('/api/training/audit')
    def training_audit(request:Request):
        admin(request);return training.audit()

    @app.get('/api/training/status')
    def training_status(request:Request):
        admin(request);return training.status()

    @app.post('/api/training/start')
    async def training_start(request:Request):
        admin(request);return training.start(await payload(request))

    @app.post('/api/training/stop')
    def training_stop(request:Request):
        admin(request);return {'stopping':training.stop()}

    @app.post('/api/setup')
    async def setup(request:Request):
        data=await payload(request)
        from starlette.concurrency import run_in_threadpool
        await run_in_threadpool(store.bootstrap,data.get('key'),data.get('username'),data.get('password'))
        return {'ok':True}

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
        elif action=='disable':store.disable(name,actor)
        elif action=='unlock':store.unlock(name)
        else:raise ValueError('Invalid action')
        return {'ok':True}

    @app.post('/api/users/bulk')
    async def bulk_users(request:Request):
        actor=user(request);data=await payload(request)
        from starlette.concurrency import run_in_threadpool
        names=await run_in_threadpool(store.add_users,data.get('accounts'),actor)
        return {'created':names}

    @app.get('/api/team-progress')
    def team_progress(request:Request):
        user(request);return store.member_progress()

    @app.get('/api/recordings')
    def recordings(request:Request):
        name=user(request);claims=store.claims();counts=store.counts();items=[]
        for k,p in catalog.sources.items():
            total=catalog.frame_count(k);done=counts.get(k,{}).get('reviewed',0)
            items.append(dict(id=k,name=p.name,bytes=p.stat().st_size,total=total,reviewed=done,
                remaining=None if total is None else total-done,active=[v for v in claims.values() if v['record']==k]))
        return dict(username=name,admin=store.is_admin(name),recordings=items)

    @app.post('/api/recordings/{key}/open')
    def open_recording(key:str,request:Request):
        user(request);key_ok(key);enqueue(f'index:{key}',lambda:catalog.index(key));return {'ok':True}

    @app.post('/api/recordings/{key}/frames/{number}/claim')
    def claim(key:str,number:int,request:Request):
        name=user(request);key_ok(key)
        index_path=catalog.root(key)/'index.json'
        if not index_path.exists():raise Conflict('Recording is still indexing')
        if not 0<=number<len(json.loads(index_path.read_text())['cloud']):raise ValueError('Invalid frame')
        return store.claim(key,name,f'{number:06d}',request.headers.get('x-claim',''))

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
            state.update(name=catalog.sources[key].name,frames=[dict(f,claim=claims.get(key+':'+f['frame']),review_complete=progress.get(f['frame'],False)) for f in manifest['frames']],config=catalog.cfg)
        return state

    @app.post('/api/recordings/{key}/frames/{number}/prepare')
    def prepare(key:str,number:int,request:Request):
        name=user(request);key_ok(key);store.lease(key,name,request.headers.get('x-claim',''),frame=f'{number:06d}')
        if number<0 or number>=1_000_000:raise HTTPException(400,'Invalid frame')
        if not (catalog.root(key)/'index.json').exists():raise HTTPException(409,'Recording is still indexing')
        if number>=len(json.loads((catalog.root(key)/'index.json').read_text())['cloud']):raise HTTPException(400,'Invalid frame')
        enqueue(f'frame:{key}:{number}',lambda:catalog.frame(key,number));return {'queued':True}

    @app.get('/api/recordings/{key}/frames/{number}')
    def frame(key:str,number:int,request:Request):
        user(request);key_ok(key);path=catalog.root(key)/'proposals'/f'{number:06d}.json'
        state=status(f'frame:{key}:{number}',path.exists)
        if state['state']=='ready':
            saved,version=store.read(key,f'{number:06d}')
            record=saved or json.loads(path.read_text())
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
        user(request);key_ok(key);path=catalog.root(key)/'points'/f'{number:06d}.npz'
        if not path.exists():raise HTTPException(404,'Frame not prepared')
        with np.load(path) as data:blob=data['points'][:,:3].astype('<f4').tobytes()
        return Response(blob,media_type='application/octet-stream')

    @app.get('/api/recordings/{key}/frames/{number}/image')
    def image(key:str,number:int,request:Request):
        user(request);key_ok(key);path=catalog.root(key)/'images'/f'{number:06d}.jpg'
        if not path.exists():raise HTTPException(404,'No synchronized image')
        return FileResponse(path,media_type='image/jpeg')

    @app.post('/api/recordings/{key}/frames/{number}')
    async def save(key:str,number:int,request:Request):
        name=user(request);key_ok(key);data=await payload(request)
        root=catalog.root(key);path=root/'proposals'/f'{number:06d}.json'
        if not path.exists():raise HTTPException(404,'Frame not prepared')
        validated=validate_review(data,json.loads(path.read_text()),catalog.cfg['classes'])
        # Serialize publication within a recording and never report export success prematurely.
        with catalog.lock(key):
            result=store.save(key,f'{number:06d}',name,request.headers.get('x-claim',''),data.get('revision'),validated)
            try:output=materialize(root,Path(cache)/'kitti'/key,result)
            except Exception as error:output=dict(ready=False,reason=str(error))
        return dict(revision=result['revision'],review_complete=result['review_complete'],output=output)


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
        for sub in ['points','proposals']:(snapshot/sub).symlink_to((root/sub).resolve(),target_is_directory=True)
        (snapshot/'reviews').mkdir()
        for review in store.snapshot(key):write_json(snapshot/'reviews'/f'{review["frame"]}.json',review)
        export_kitti(snapshot,destination)
