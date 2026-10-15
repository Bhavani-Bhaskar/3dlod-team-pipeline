import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import time
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from auto_labeling.team import create_app
from auto_labeling.team_store import TeamStore,Conflict
from auto_labeling.lazy import LazyCatalog,header_stamp,nearest,triage
from auto_labeling.vision import attach_evidence

CONFIG=Path(__file__).resolve().parents[1]/'configs/recording_0.json'


class TeamTests(unittest.TestCase):
    def test_http_claim_prepare_save_and_stale_save(self):
        from auto_labeling.__main__ import write_json
        import numpy as np
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir()
            (data/'recording_0.mcap').touch()
            app=create_app(data,root/'cache',CONFIG);cat=app.state.catalog;key=next(iter(cat.sources))
            store=app.state.store
            for name in ['alice','bob']:store.add_user(name,'a-long-test-password')
            def index(k):
                dest=cat.root(k)
                for sub in ['points','proposals','reviews']:(dest/sub).mkdir(parents=True,exist_ok=True)
                write_json(dest/'index.json',{'cloud':[{}]})
                write_json(dest/'manifest.json',{'frames':[{'frame':'000000'}]})
            def frame(k,n):
                np.savez_compressed(cat.root(k)/'points/000000.npz',points=np.zeros((2,4)))
                write_json(cat.root(k)/'proposals/000000.json',{'frame':'000000','objects':[{'id':'box-0','center':[2,0,1],'dimensions':[.6,.4,1.6],'yaw':0,'class':'Pedestrian','status':'pending'}],'review_complete':False})
            with patch.object(cat,'index',side_effect=index),patch.object(cat,'frame',side_effect=frame),TestClient(app) as client:
                a={'Authorization':'Bearer '+client.post('/api/login',json={'username':'alice','password':'a-long-test-password'}).json()['token']}
                b={'Authorization':'Bearer '+client.post('/api/login',json={'username':'bob','password':'a-long-test-password'}).json()['token']}
                url=f'/api/recordings/{key}'
                client.post(url+'/open',headers=a)
                for _ in range(100):
                    if client.get(url,headers=a).json()['state']=='ready':break
                    time.sleep(.01)
                claim=client.post(url+'/frames/0/claim',headers=a);self.assertEqual(claim.status_code,200);a['X-Claim']=claim.json()['token']
                self.assertEqual(client.post(url+'/frames/0/claim',headers=b).status_code,409)
                self.assertEqual(client.post(url+'/frames/0/prepare',headers=a).status_code,200)
                for _ in range(100):
                    r=client.get(url+'/frames/0',headers=a).json()
                    if r['state']=='ready':break
                    time.sleep(.01)
                self.assertEqual(r['state'],'ready');review=r['record']
                self.assertEqual(len(client.get(url+'/frames/0/points',headers=a).content),2*3*4)
                review['objects'][0]['status']='accepted';review['review_complete']=True
                self.assertEqual(client.post(url+'/frames/0',headers=b,json=review).status_code,409)
                result=client.post(url+'/frames/0',headers=a,json=review)
                self.assertEqual(result.status_code,200);self.assertEqual(result.json()['revision'],1)
                self.assertEqual(client.post(url+'/frames/0',headers=a,json=review).status_code,409)
                self.assertTrue(client.get(url+'/frames/0',headers=a).json()['record']['review_complete'])
                self.assertEqual(client.post(url+'/release',headers=a).status_code,200)

    def test_concurrent_claims_only_one_winner(self):
        with TemporaryDirectory() as tmp:
            store=TeamStore(Path(tmp)/'team.sqlite3')
            def attempt(name):
                try:return store.claim('one',name)
                except Conflict:return None
            with ThreadPoolExecutor(2) as pool:results=list(pool.map(attempt,['alice','bob']))
            self.assertEqual(sum(r is not None for r in results),1)
            owner=store.claims()['one:000000']['name']
            with self.assertRaises(Conflict):store.claim('two',owner)
            other='bob' if owner=='alice' else 'alice'
            store.claim('two',other)
            self.assertEqual(len(store.claims()),2)

    def test_expiry_and_stale_revision_cannot_overwrite(self):
        with TemporaryDirectory() as tmp:
            store=TeamStore(Path(tmp)/'team.sqlite3');claim=store.claim('one','alice')
            saved=store.save('one','000000','alice',claim['token'],0,{'review_complete':False,'objects':[]})
            self.assertEqual(saved['revision'],1)
            with self.assertRaises(Conflict):store.save('one','000000','alice',claim['token'],0,{'review_complete':True})
            with store.connect() as db:db.execute('UPDATE frame_claims SET expires=0')
            store.claim('one','bob')
            with self.assertRaises(Conflict):store.save('one','000000','alice',claim['token'],1,{'review_complete':True})
            self.assertFalse(store.read('one','000000')[0]['review_complete'])
            with store.connect() as db:self.assertEqual(db.execute('SELECT count(*) FROM audit').fetchone()[0],1)

    def test_auth_and_catalog_do_not_decode_or_generate(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir()
            for name in ['recording_0.mcap','recording_1.mcap','recording_10_filtered.mcap']:(data/name).touch()
            app=create_app(data,root/'cache',CONFIG);app.state.store.add_user('alice','a-long-test-password')
            with patch('auto_labeling.lazy.make_reader',side_effect=AssertionError('Must not read MCAP on startup')):
                with TestClient(app) as client:
                    self.assertEqual(client.get('/api/recordings').status_code,401)
                    self.assertEqual(client.post('/api/login',json={'username':'alice','password':'wrong'}).status_code,401)
                    login=client.post('/api/login',json={'username':'alice','password':'a-long-test-password'})
                    self.assertEqual(login.status_code,200)
                    headers={'Authorization':'Bearer '+login.json()['token']}
                    response=client.get('/api/recordings',headers=headers)
                    self.assertEqual(response.status_code,200)
                    self.assertEqual(len(response.json()['recordings']),2)
                    self.assertFalse((root/'cache/records').exists())
                    self.assertEqual(client.get('/api/recordings/no-such-recording',headers=headers).status_code,404)

    def test_timestamp_matching_and_endian(self):
        self.assertEqual(header_stamp(b'\x00\x01\x00\x00'+struct.pack('<iI',12,345),0),12000000345)
        self.assertEqual(header_stamp(b'\x00\x00\x00\x00'+struct.pack('>iI',12,345),0),12000000345)
        images=[{'stamp_ns':i} for i in [100,179,250]]
        self.assertEqual(nearest(images,220,50)['stamp_ns'],250)
        self.assertIsNone(nearest(images,400,50))

    def test_geometry_and_camera_evidence_keep_uncertain_objects(self):
        trunk={'center':[3,0,0],'dimensions':[.3,.2,4],'flags':[],'class':'Pedestrian'}
        triage(trunk,None);self.assertEqual(trunk['review_priority'],'uncertain')
        person={'center':[3,0,0],'dimensions':[.6,.4,1.6],'flags':[],'class':'Pedestrian','image_bbox':[1,1,11,21]}
        triage(person,None);self.assertEqual(person['review_priority'],'candidate')
        attach_evidence([person],[{'label':'person','score':.9,'bbox':[1,1,11,21]}])
        self.assertEqual(person['suggested_class'],'Pedestrian')
        attach_evidence([person],[])
        self.assertEqual(person['review_priority'],'uncertain')
        self.assertEqual(person['class'],'Pedestrian')

    def test_same_recording_multiple_users_and_atomic_switch(self):
        with TemporaryDirectory() as tmp:
            store=TeamStore(Path(tmp)/'db')
            a=store.claim('one','alice','000000');b=store.claim('one','bob','000001')
            with self.assertRaises(Conflict):store.claim('one','alice','000001',a['token'])
            self.assertEqual(store.claims()['one:000000']['name'],'alice')
            with self.assertRaises(Conflict):store.save('one','000001','alice',a['token'],0,{})
            a2=store.claim('one','alice','000002',a['token'])
            self.assertNotIn('one:000000',store.claims())
            self.assertEqual(len(store.claims()),2)
            with self.assertRaises(Conflict):store.lease('one','alice',a['token'])
            store.lease('one','alice',a2['token'],True)
            self.assertEqual(len(store.claims()),1)

    def test_browser_admin_setup_and_permissions(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'data').mkdir();app=create_app(root/'data',root/'cache',CONFIG)
            store=app.state.store;key=store.setup_token()
            with TestClient(app) as client:
                body={'key':key,'username':'owner','password':'long-admin-password'}
                self.assertEqual(client.post('/api/setup',json={**body,'key':'bad'}).status_code,400)
                self.assertEqual(client.post('/api/setup',json=body).status_code,200)
                self.assertEqual(client.post('/api/setup',json=body).status_code,409)
                token=client.post('/api/login',json=body).json()['token'];h={'Authorization':'Bearer '+token}
                self.assertEqual(client.post('/api/users',headers=h,json={'username':'alice','password':'long-user-password'}).status_code,200)
                a={'Authorization':'Bearer '+client.post('/api/login',json={'username':'alice','password':'long-user-password'}).json()['token']}
                self.assertEqual(client.get('/api/users',headers=a).status_code,403)
                store.claim('one','alice')
                self.assertEqual(client.post('/api/users',headers=h,json={'username':'alice','action':'disable'}).status_code,200)
                self.assertEqual(client.get('/api/recordings',headers=a).status_code,401)
                self.assertEqual(store.claims(),{})

    def test_ground_suggestion_preserves_original_and_trees(self):
        import numpy as np
        from auto_labeling.geometry import ground_completion
        box={'center':[0,0,1.2],'dimensions':[.6,.4,1.0],'yaw':0,'flags':[]}
        ground=np.array([[x,y,0] for x in [-.3,0,.3] for y in [-.3,0,.3]])
        ground_completion(box,ground,[0,0,1,0],{'enabled':True})
        self.assertEqual(box['dimensions'],[.6,.4,1.0])
        suggestion=box['ground_completion']
        self.assertAlmostEqual(suggestion['center'][2]-suggestion['dimensions'][2]/2,.03)
        tree={'center':[0,0,2.5],'dimensions':[.6,.4,5],'yaw':0,'flags':[]}
        ground_completion(tree,ground,[0,0,1,0],{'enabled':True})
        self.assertNotIn('ground_completion',tree)

    def test_deleted_proposal_can_complete_and_is_audited(self):
        from auto_labeling.review import validate_review
        box={'id':'b','class':'Trees','status':'deleted','center':[0,0,1],'dimensions':[1,1,2],'yaw':0}
        proposal={'frame':'000000','objects':[box]}
        result=validate_review(dict(proposal,review_complete=True),proposal,['Pedestrian','Car','Bikes','Trees'])
        self.assertTrue(result['review_complete'])
        self.assertEqual(result['objects'][0]['status'],'deleted')
