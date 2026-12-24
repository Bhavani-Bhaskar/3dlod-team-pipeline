"""SQLite accounts, leases, versioned reviews and an append-only review audit."""
import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


class Conflict(ValueError):pass


class TeamStore:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.executescript('''
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS users(name TEXT PRIMARY KEY,salt TEXT NOT NULL,digest TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY,name TEXT NOT NULL,expires REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS claims(record TEXT PRIMARY KEY,name TEXT UNIQUE NOT NULL,token TEXT NOT NULL,expires REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS reviews(record TEXT NOT NULL,frame TEXT NOT NULL,revision INTEGER NOT NULL,data TEXT NOT NULL,PRIMARY KEY(record,frame));
            CREATE TABLE IF NOT EXISTS frame_claims(record TEXT NOT NULL,frame TEXT NOT NULL,name TEXT UNIQUE NOT NULL,token TEXT NOT NULL,expires REAL NOT NULL,PRIMARY KEY(record,frame));
            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,record TEXT,frame TEXT,revision INTEGER,name TEXT,at REAL,data TEXT);
            CREATE TABLE IF NOT EXISTS completions(record TEXT NOT NULL,frame TEXT NOT NULL,name TEXT NOT NULL,completed_at REAL NOT NULL,PRIMARY KEY(record,frame));
            CREATE TABLE IF NOT EXISTS account_creations(name TEXT PRIMARY KEY,created_by TEXT NOT NULL,created_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS box_propagations(record TEXT NOT NULL,target_frame TEXT NOT NULL,source_frame TEXT NOT NULL,
                box_id TEXT NOT NULL,data TEXT NOT NULL,created_at REAL NOT NULL,PRIMARY KEY(record,target_frame,box_id));
            CREATE TABLE IF NOT EXISTS tree_exemplar_audits(
                candidate TEXT PRIMARY KEY, record TEXT NOT NULL, frame TEXT NOT NULL, box_id TEXT NOT NULL,
                status TEXT NOT NULL, reviewer TEXT NOT NULL, reviewed_at REAL NOT NULL,
                box_json TEXT NOT NULL, metrics_json TEXT NOT NULL, note TEXT NOT NULL DEFAULT ''
            );
            ''')
            # This deliberately does not backfill earlier reviews. The leaderboard
            # begins when this version first opens the database.
            db.execute('INSERT OR IGNORE INTO meta(key,value) VALUES(?,?)',('progress_started_at',str(time.time())))
            columns={row['name'] for row in db.execute('PRAGMA table_info(users)')}
            if 'role' not in columns:db.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'reviewer'")
            if 'enabled' not in columns:db.execute('ALTER TABLE users ADD COLUMN enabled INTEGER NOT NULL DEFAULT 1')
        self.path.chmod(0o600)

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=20);db.row_factory=sqlite3.Row
        try:
            with db:yield db
        finally:db.close()

    @staticmethod
    def digest(password,salt):
        return hashlib.pbkdf2_hmac('sha256',password.encode(),bytes.fromhex(salt),600000).hex()

    @staticmethod
    def credentials(name,password):
        if not isinstance(name,str) or not name or len(name)>60 or not all(c.isalnum() or c in '-_.' for c in name):raise ValueError('Use letters, numbers, dash, underscore or dot for usernames')
        if not isinstance(password,str) or not 12<=len(password)<=512:raise ValueError('Use a password of 12 to 512 characters')

    def add_user(self,name,password,role='reviewer',create_only=False):
        self.credentials(name,password)
        if role not in ('admin','reviewer'):raise ValueError('Invalid role')
        salt=secrets.token_hex(16);digest=self.digest(password,salt)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT role FROM users WHERE name=?',(name,)).fetchone()
            if old and create_only:raise Conflict('Username already exists')
            # Resetting an existing account preserves its role.
            role=old['role'] if old else role
            db.execute('INSERT INTO users(name,salt,digest,role,enabled) VALUES(?,?,?,?,1) ON CONFLICT(name) DO UPDATE SET salt=excluded.salt,digest=excluded.digest,enabled=1',(name,salt,digest,role))
            db.execute('DELETE FROM sessions WHERE name=?',(name,))
            db.execute('DELETE FROM frame_claims WHERE name=?',(name,))

    def add_users(self,accounts,actor):
        if not isinstance(accounts,list) or not 1<=len(accounts)<=50:
            raise ValueError('Provide between 1 and 50 accounts')
        prepared=[];names=[]
        for account in accounts:
            if not isinstance(account,dict):raise ValueError('Each account must be an object')
            name,password=account.get('username'),account.get('password')
            self.credentials(name,password)
            if name in names:raise ValueError(f'Duplicate username in request: {name}')
            names.append(name);salt=secrets.token_hex(16)
            prepared.append((name,salt,self.digest(password,salt)))
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            placeholders=','.join('?' for _ in names)
            existing=[r['name'] for r in db.execute(f'SELECT name FROM users WHERE name IN ({placeholders})',names)]
            if existing:raise Conflict('Username already exists: '+', '.join(sorted(existing)))
            now=time.time()
            for name,salt,digest in prepared:
                db.execute("INSERT INTO users(name,salt,digest,role,enabled) VALUES(?,?,?,'reviewer',1)",(name,salt,digest))
                db.execute('INSERT INTO account_creations VALUES(?,?,?)',(name,actor,now))
        return names

    def needs_setup(self):
        with self.connect() as db:return db.execute("SELECT count(*) FROM users WHERE role='admin' AND enabled=1").fetchone()[0]==0

    def setup_token(self):
        if not self.needs_setup():return None
        keyfile=self.path.parent/'setup.key'
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if keyfile.exists():token=keyfile.read_text().strip()
            else:
                token=secrets.token_urlsafe(32)
                import os
                fd=os.open(keyfile,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
                with os.fdopen(fd,'w') as file:file.write(token)
            db.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',('setup_digest',hashlib.sha256(token.encode()).hexdigest()))
        return token

    def bootstrap(self,token,name,password):
        self.credentials(name,password);salt=secrets.token_hex(16);digest=self.digest(password,salt)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute("SELECT count(*) FROM users WHERE role='admin' AND enabled=1").fetchone()[0]:raise Conflict('Administrator already configured')
            expected=db.execute("SELECT value FROM meta WHERE key='setup_digest'").fetchone()
            if not isinstance(token,str) or not expected or not hmac.compare_digest(hashlib.sha256(token.encode()).hexdigest(),expected['value']):raise ValueError('Invalid setup key; use the private setup link printed on the host')
            db.execute("INSERT INTO users(name,salt,digest,role,enabled) VALUES(?,?,?,'admin',1) ON CONFLICT(name) DO UPDATE SET salt=excluded.salt,digest=excluded.digest,role='admin',enabled=1",(name,salt,digest))
            db.execute('DELETE FROM sessions WHERE name=?',(name,))
            db.execute("DELETE FROM meta WHERE key='setup_digest'")

    def is_admin(self,name):
        with self.connect() as db:return db.execute("SELECT 1 FROM users WHERE name=? AND role='admin' AND enabled=1",(name,)).fetchone() is not None

    def users(self):
        with self.connect() as db:return [dict(r) for r in db.execute('SELECT name,role,enabled FROM users ORDER BY name')]

    def disable(self,name,actor):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if name==actor:raise ValueError('You cannot disable your own account')
            db.execute('UPDATE users SET enabled=0 WHERE name=?',(name,))
            db.execute('DELETE FROM sessions WHERE name=?',(name,))
            db.execute('DELETE FROM frame_claims WHERE name=?',(name,))

    def unlock(self,name):
        with self.connect() as db:db.execute('DELETE FROM frame_claims WHERE name=?',(name,))

    def login(self,name,password):
        with self.connect() as db:
            row=db.execute('SELECT * FROM users WHERE name=?',(name,)).fetchone()
            computed=self.digest(password,row['salt'] if row else '00'*16)
            if row is None or not row['enabled'] or not hmac.compare_digest(computed,row['digest']):return None
            token=secrets.token_urlsafe(32)
            db.execute('DELETE FROM sessions WHERE expires<?',(time.time(),))
            db.execute('INSERT INTO sessions VALUES(?,?,?)',(hashlib.sha256(token.encode()).hexdigest(),name,time.time()+86400))
            return token

    def user(self,token):
        with self.connect() as db:
            row=db.execute('SELECT sessions.name FROM sessions JOIN users ON users.name=sessions.name WHERE token=? AND expires>? AND users.enabled=1',(hashlib.sha256(token.encode()).hexdigest(),time.time())).fetchone()
        return row['name'] if row else None

    def logout(self,token):
        with self.connect() as db:db.execute('DELETE FROM sessions WHERE token=?',(hashlib.sha256(token.encode()).hexdigest(),))

    def claims(self,record=None):
        with self.connect() as db:
            rows=db.execute('SELECT * FROM frame_claims WHERE expires>?',(time.time(),))
            return {f"{r['record']}:{r['frame']}":dict(record=r['record'],frame=r['frame'],name=r['name'],expires=r['expires']) for r in rows if record is None or r['record']==record}

    def claim(self,record,name,frame='000000',current_token=''):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE');db.execute('DELETE FROM frame_claims WHERE expires<=?',(time.time(),))
            target=db.execute('SELECT * FROM frame_claims WHERE record=? AND frame=?',(record,frame)).fetchone()
            if target and target['name']!=name:raise Conflict(f"Frame {frame} is being reviewed by {target['name']}")
            own=db.execute('SELECT * FROM frame_claims WHERE name=?',(name,)).fetchone()
            if own and not hmac.compare_digest(own['token'],current_token):raise Conflict('This account already holds a frame in another tab; release it or resume with its lock token')
            token=own['token'] if own and own['record']==record and own['frame']==frame else secrets.token_urlsafe(24)
            db.execute('DELETE FROM frame_claims WHERE name=?',(name,))
            expires=time.time()+900
            db.execute('INSERT INTO frame_claims VALUES(?,?,?,?,?)',(record,frame,name,token,expires))
            return dict(token=token,expires=expires,frame=frame,record=record)

    @staticmethod
    def check_claim(db,record,name,token,frame=None):
        row=db.execute('SELECT * FROM frame_claims WHERE record=? AND name=?',(record,name)).fetchone()
        if not row or (frame is not None and row['frame']!=frame) or not hmac.compare_digest(row['token'],token) or row['expires']<=time.time():
            raise Conflict('Frame lock expired or belongs to another reviewer; select the frame again before saving')
        return row

    def lease(self,record,name,token,release=False,frame=None):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE');row=self.check_claim(db,record,name,token,frame)
            if release:db.execute('DELETE FROM frame_claims WHERE name=?',(name,))
            else:db.execute('UPDATE frame_claims SET expires=? WHERE name=?',(time.time()+900,name))

    def counts(self):
        with self.connect() as db:
            return {r['record']:dict(reviewed=r['done'],drafts=r['total']-r['done']) for r in db.execute('''
                SELECT reviews.record,count(*) AS total,sum(CASE WHEN json_extract(data,'$.review_complete')
                AND NOT EXISTS(SELECT 1 FROM box_propagations p WHERE p.record=reviews.record AND p.target_frame=reviews.frame)
                THEN 1 ELSE 0 END) AS done FROM reviews GROUP BY reviews.record''')}

    def member_progress(self):
        with self.connect() as db:
            start=float(db.execute("SELECT value FROM meta WHERE key='progress_started_at'").fetchone()['value'])
            members=[dict(r) for r in db.execute('''SELECT users.name,users.enabled,count(completions.frame) AS completed,
                max(completions.completed_at) AS last_completed_at FROM users LEFT JOIN completions ON completions.name=users.name
                GROUP BY users.name,users.enabled ORDER BY completed DESC,users.name''')]
            by_record={}
            for row in db.execute('SELECT name,record,count(*) AS completed FROM completions GROUP BY name,record ORDER BY name,record'):
                by_record.setdefault(row['name'],{})[row['record']]=row['completed']
            pending={member['name']:0 for member in members};active={member['name']:0 for member in members}
            for row in db.execute('SELECT record,frame,data FROM reviews'):
                data=json.loads(row['data']);name=data.get('reviewer')
                if name in pending and not data.get('review_complete'):
                    pending[name]+=1
            for row in db.execute('SELECT name FROM frame_claims WHERE expires>?',(time.time(),)):
                if row['name'] in active:active[row['name']]+=1
            for member in members:
                member['recordings']=by_record.get(member['name'],{})
                member['pending_frames']=pending.get(member['name'],0)
                member['active_frames']=active.get(member['name'],0)
            return dict(started_at=start,total=sum(m['completed'] for m in members),members=members)

    def read(self,record,frame):
        with self.connect() as db:row=db.execute('SELECT * FROM reviews WHERE record=? AND frame=?',(record,frame)).fetchone()
        return (json.loads(row['data']),row['revision']) if row else (None,0)

    def tree_audits(self):
        """Return the separate human audit decisions for tree exemplars."""
        with self.connect() as db:
            rows=db.execute('SELECT * FROM tree_exemplar_audits').fetchall()
        return {row['candidate']:{
            'candidate':row['candidate'], 'record':row['record'], 'frame':row['frame'],
            'box_id':row['box_id'], 'status':row['status'], 'reviewer':row['reviewer'],
            'reviewed_at':row['reviewed_at'], 'box':json.loads(row['box_json']),
            'metrics':json.loads(row['metrics_json']), 'note':row['note']
        } for row in rows}

    def save_tree_audit(self,candidate,record,frame,box_id,status,reviewer,box,metrics,note=''):
        if status not in ('approved','rejected','pending'):
            raise ValueError('Audit status must be approved, rejected or pending')
        if not isinstance(note,str) or len(note)>2000:
            raise ValueError('Audit note must be 2000 characters or fewer')
        now=time.time()
        with self.connect() as db:
            db.execute('''INSERT INTO tree_exemplar_audits
                (candidate,record,frame,box_id,status,reviewer,reviewed_at,box_json,metrics_json,note)
                VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(candidate) DO UPDATE SET record=excluded.record,frame=excluded.frame,
                box_id=excluded.box_id,status=excluded.status,reviewer=excluded.reviewer,
                reviewed_at=excluded.reviewed_at,box_json=excluded.box_json,
                metrics_json=excluded.metrics_json,note=excluded.note''',
                (candidate,record,frame,box_id,status,reviewer,now,
                 json.dumps(box,separators=(',',':')),json.dumps(metrics,separators=(',',':')),note))
        return {'candidate':candidate,'status':status,'reviewer':reviewer,'reviewed_at':now,'note':note}

    def save(self,record,frame,name,claim,revision,data):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE');self.check_claim(db,record,name,claim,frame)
            old=db.execute('SELECT revision,data FROM reviews WHERE record=? AND frame=?',(record,frame)).fetchone()
            current=old['revision'] if old else 0
            was_complete=bool(json.loads(old['data']).get('review_complete')) if old else False
            if type(revision) is not int or revision!=current:raise Conflict('This frame changed in another tab; reload before saving')
            result=dict(data,reviewer=name,revision=current+1)
            encoded=json.dumps(result,allow_nan=False)
            db.execute('INSERT OR REPLACE INTO reviews VALUES(?,?,?,?)',(record,frame,current+1,encoded))
            db.execute('INSERT INTO audit(record,frame,revision,name,at,data) VALUES(?,?,?,?,?,?)',(record,frame,current+1,name,time.time(),encoded))
            if result.get('review_complete') and not was_complete:
                db.execute('INSERT OR IGNORE INTO completions VALUES(?,?,?,?)',(record,frame,name,time.time()))
            db.execute('DELETE FROM box_propagations WHERE record=? AND target_frame=?',(record,frame))
            return result

    def progress(self,record):
        with self.connect() as db:
            result={r['frame']:json.loads(r['data'])['review_complete'] for r in db.execute('SELECT frame,data FROM reviews WHERE record=?',(record,))}
            for row in db.execute('SELECT DISTINCT target_frame FROM box_propagations WHERE record=?',(record,)):
                result[row['target_frame']]=False
            return result

    @staticmethod
    def _apply_carries(db,record,frame,actor):
        rows=list(db.execute('SELECT data FROM box_propagations WHERE record=? AND target_frame=? ORDER BY created_at',(record,frame)))
        if not rows:return None,0
        saved=db.execute('SELECT revision,data FROM reviews WHERE record=? AND frame=?',(record,frame)).fetchone()
        if saved is None:return None,0
        from .box_carry import apply_carry_actions
        data=json.loads(saved['data']);data,changed=apply_carry_actions(data,[json.loads(row['data']) for row in rows])
        db.execute('DELETE FROM box_propagations WHERE record=? AND target_frame=?',(record,frame))
        if not changed:return data,0
        revision=saved['revision']+1;data.update(revision=revision,reviewer=actor,propagated_at=time.time())
        encoded=json.dumps(data,allow_nan=False)
        db.execute('UPDATE reviews SET revision=?,data=? WHERE record=? AND frame=?',(revision,encoded,record,frame))
        db.execute('INSERT INTO audit(record,frame,revision,name,at,data) VALUES(?,?,?,?,?,?)',
                   (record,frame,revision,'propagation:'+actor,time.time(),encoded))
        return data,changed

    def queue_carries(self,record,source_frame,target_frame,actions,actor):
        """Queue temporal edits and immediately reopen an unlocked saved target."""
        if not actions:return {'queued':0,'applied':0,'review':None}
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE');now=time.time()
            for action in actions:
                db.execute('INSERT OR REPLACE INTO box_propagations VALUES(?,?,?,?,?,?)',
                    (record,target_frame,source_frame,action['box']['id'],json.dumps(action,allow_nan=False),now))
            locked=db.execute('SELECT 1 FROM frame_claims WHERE record=? AND frame=? AND expires>?',(record,target_frame,now)).fetchone()
            review,applied=(None,0) if locked else self._apply_carries(db,record,target_frame,actor)
            queued=db.execute('SELECT count(*) FROM box_propagations WHERE record=? AND target_frame=?',(record,target_frame)).fetchone()[0]
            return {'queued':queued,'applied':applied,'review':review}

    def apply_pending_carries(self,record,frame,name,claim):
        """Apply queued edits after the target reviewer has acquired its frame lock."""
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE');self.check_claim(db,record,name,claim,frame)
            return self._apply_carries(db,record,frame,name)

    def pending_carries(self,record,frame):
        with self.connect() as db:
            return [json.loads(r['data']) for r in db.execute(
                'SELECT data FROM box_propagations WHERE record=? AND target_frame=? ORDER BY created_at',(record,frame))]

    def snapshot(self,record):
        with self.connect() as db:
            return [json.loads(r['data']) for r in db.execute('SELECT data FROM reviews WHERE record=? ORDER BY frame',(record,))]
