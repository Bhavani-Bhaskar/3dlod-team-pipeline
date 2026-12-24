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
            with patch.object(cat,'preparation_state',return_value={'state':'ready'}),patch.object(cat,'index',side_effect=index),patch.object(cat,'frame',side_effect=frame),TestClient(app) as client:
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

    def test_propagation_waits_for_locked_target_then_reopens_it(self):
        with TemporaryDirectory() as tmp:
            store=TeamStore(Path(tmp)/'team.sqlite3')
            source_box={'id':'manual-1','class':'Pedestrian','status':'accepted','center':[4,0,1],
                        'dimensions':[.6,.4,1.7],'yaw':0,'flags':['human_drawn']}
            target_box={**source_box,'center':[3,0,1],'flags':['human_propagated']}
            source_claim=store.claim('one','alice','000250')
            source=store.save('one','000250','alice',source_claim['token'],0,
                              {'frame':'000250','review_complete':True,'objects':[source_box]})
            store.lease('one','alice',source_claim['token'],True)
            target_claim=store.claim('one','bob','000251')
            store.save('one','000251','bob',target_claim['token'],0,
                       {'frame':'000251','review_complete':True,'objects':[target_box]})
            from auto_labeling.box_carry import carry_actions
            queued=store.queue_carries('one','000250','000251',carry_actions(source),'alice')
            self.assertEqual(queued['queued'],1)
            self.assertFalse(store.progress('one')['000251'])
            self.assertTrue(store.read('one','000251')[0]['review_complete'])
            store.lease('one','bob',target_claim['token'],True)
            new_claim=store.claim('one','carol','000251')
            _,changed=store.apply_pending_carries('one','000251','carol',new_claim['token'])
            self.assertEqual(changed,1)
            reopened,_=store.read('one','000251')
            self.assertFalse(reopened['review_complete'])
            self.assertEqual(reopened['objects'][0]['center'][0],4)
            self.assertEqual(reopened['objects'][0]['status'],'pending')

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

    def test_describe_does_not_duplicate_preparation_fields(self):
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/'recording.mcap';source.touch()
            catalog=LazyCatalog.__new__(LazyCatalog)
            catalog.sources={'record':source}
            catalog.inventories={'record':[]}
            with patch.object(catalog,'root',return_value=Path(tmp)/'record'), \
                    patch.object(catalog,'preparation_state',return_value={
                        'state':'queued',
                        'identity':{'name':'recording.mcap','size':0,'mtime_ns':0},
                        'topics':{'lidar':'/point_cloud_raw'},
                        'processed':0,
                    }):
                detail=catalog.describe('record')
            self.assertEqual(detail['state'],'queued')
            self.assertEqual(detail['topics'],[])
            self.assertEqual(detail['processed'],0)
            self.assertEqual(detail['identity']['name'],'recording.mcap')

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
                self.assertEqual(client.post('/api/register',json={'username':'self-registered','password':'long-self-password'}).status_code,200)
                self.assertEqual(client.post('/api/login',json={'username':'self-registered','password':'long-self-password'}).status_code,200)
                token=client.post('/api/login',json=body).json()['token'];h={'Authorization':'Bearer '+token}
                self.assertEqual(client.post('/api/users',headers=h,json={'username':'alice','password':'long-user-password'}).status_code,200)
                a={'Authorization':'Bearer '+client.post('/api/login',json={'username':'alice','password':'long-user-password'}).json()['token']}
                self.assertEqual(client.get('/api/users',headers=a).status_code,403)
                self.assertEqual(client.get('/admin',headers=a).status_code,403)
                self.assertEqual(client.get('/team-progress',headers=a).status_code,200)
                self.assertEqual(client.get('/create-users',headers=a).status_code,403)
                self.assertEqual(client.post('/api/users/bulk',headers=a,json={'accounts':[
                    {'username':'reviewer-cannot-create','password':'long-user-password'}]}).status_code,403)
                created=client.post('/api/users/bulk',headers=h,json={'accounts':[
                    {'username':'bob','password':'long-user-password'},
                    {'username':'carol','password':'another-long-password'}]})
                self.assertEqual(created.status_code,200)
                self.assertEqual(created.json()['created'],['bob','carol'])
                duplicate=client.post('/api/users/bulk',headers=h,json={'accounts':[
                    {'username':'dave','password':'long-user-password'},
                    {'username':'bob','password':'long-user-password'}]})
                self.assertEqual(duplicate.status_code,409)
                self.assertIsNone(store.login('dave','long-user-password'))
                self.assertEqual(client.get('/admin',headers=h).status_code,200)
                store.claim('one','alice')
                self.assertEqual(client.post('/api/users',headers=h,json={'username':'alice','action':'disable'}).status_code,200)
                self.assertEqual(client.get('/api/recordings',headers=a).status_code,401)
                self.assertEqual(store.claims(),{})

    def test_progress_counts_first_completion_once(self):
        with TemporaryDirectory() as tmp:
            store=TeamStore(Path(tmp)/'team.sqlite3')
            store.add_user('alice','a-long-test-password')
            store.add_user('bob','another-long-password')
            alice=store.claim('record-a','alice','000001')
            store.save('record-a','000001','alice',alice['token'],0,{'review_complete':True,'objects':[]})
            store.save('record-a','000001','alice',alice['token'],1,{'review_complete':True,'objects':[]})
            bob=store.claim('record-a','bob','000002')
            store.save('record-a','000002','bob',bob['token'],0,{'review_complete':False,'objects':[]})
            store.save('record-a','000002','bob',bob['token'],1,{'review_complete':True,'objects':[]})
            progress=store.member_progress();members={m['name']:m for m in progress['members']}
            self.assertEqual(progress['total'],2)
            self.assertEqual(members['alice']['completed'],1)
            self.assertEqual(members['bob']['completed'],1)
            self.assertEqual(members['alice']['recordings'],{'record-a':1})

    def test_progress_does_not_backfill_earlier_reviews(self):
        with TemporaryDirectory() as tmp:
            store=TeamStore(Path(tmp)/'team.sqlite3')
            store.add_user('alice','a-long-test-password')
            with store.connect() as db:
                data=json.dumps({'review_complete':True,'objects':[]})
                db.execute('INSERT INTO reviews VALUES(?,?,?,?)',('record-a','000001',1,data))
            claim=store.claim('record-a','alice','000001')
            store.save('record-a','000001','alice',claim['token'],1,{'review_complete':True,'objects':[]})
            self.assertEqual(store.member_progress()['total'],0)

    def test_bulk_user_creation_is_atomic_and_audited(self):
        with TemporaryDirectory() as tmp:
            store=TeamStore(Path(tmp)/'team.sqlite3')
            store.add_user('alice','a-long-test-password')
            names=store.add_users([
                {'username':'bob','password':'another-long-password'},
                {'username':'carol','password':'third-long-password'}],'alice')
            self.assertEqual(names,['bob','carol'])
            self.assertIsNotNone(store.login('bob','another-long-password'))
            with self.assertRaises(Conflict):store.add_users([
                {'username':'dave','password':'another-long-password'},
                {'username':'bob','password':'another-long-password'}],'alice')
            self.assertIsNone(store.login('dave','another-long-password'))
            with store.connect() as db:
                audit=[tuple(row) for row in db.execute('SELECT name,created_by FROM account_creations ORDER BY name')]
            self.assertEqual(audit,[('bob','alice'),('carol','alice')])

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
        box={'id':'b','class':'Trees','status':'deleted','center':[0,0,1],'dimensions':[1,1,2],'yaw':0,'proposal_mode_previous_status':'accepted'}
        proposal={'frame':'000000','objects':[box]}
        result=validate_review(dict(proposal,review_complete=True),proposal,['Pedestrian','Car','Bikes','Trees'])
        self.assertTrue(result['review_complete'])
        self.assertEqual(result['objects'][0]['status'],'deleted')
        self.assertEqual(result['objects'][0]['proposal_mode_previous_status'],'accepted')

    def test_immediate_kitti_files_and_deleted_box(self):
        import numpy as np
        from PIL import Image
        from auto_labeling.live_export import materialize
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'record';out=Path(tmp)/'kitti'
            for sub in ['points','images','reviews']:(root/sub).mkdir(parents=True)
            np.savez(root/'points/000000.npz',points=np.array([[10,0,0,20]],dtype=float))
            Image.new('RGB',(640,360)).save(root/'images/000000.jpg')
            camera={'overlay_available':True,'transform':[[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]],'projection':[[500,0,320,0],[0,500,180,0],[0,0,1,0]],'size':[640,360]}
            box={'id':'b','class':'Pedestrian','status':'accepted','center':[10,0,1],'dimensions':[.6,.4,1.8],'yaw':0}
            review={'frame':'000000','revision':1,'objects':[box],'camera':camera,'review_complete':True}
            self.assertTrue(materialize(root,out,review)['ready'])
            self.assertTrue((root/'reviews/000000.json').exists())
            self.assertEqual((out/'ImageSets/train.txt').read_text(),'000000\n')
            self.assertEqual(len((out/'training/label_2/000000.txt').read_text().split()),15)
            self.assertEqual((out/'training/velodyne/000000.bin').stat().st_size,16)
            box['status']='deleted';review['revision']=2
            materialize(root,out,review)
            self.assertEqual((out/'training/label_2/000000.txt').read_text(),'')
            self.assertEqual(json.loads((out/'ready/000000.json').read_text())['revision'],2)

    def test_automatic_ground_preserves_restore_and_human_edits(self):
        from auto_labeling.geometry import apply_ground_completion
        box={'class':'Pedestrian','status':'pending','center':[1,2,1],'dimensions':[.6,.4,1],'yaw':0,'flags':[],
            'ground_completion':{'center':[1,2,.75],'dimensions':[.6,.4,1.5],'yaw':0}}
        self.assertTrue(apply_ground_completion(box))
        self.assertEqual(box['observed_box']['dimensions'],[.6,.4,1])
        self.assertEqual(box['dimensions'],[.6,.4,1.5])
        box['center'][2]=2
        self.assertFalse(apply_ground_completion(box));self.assertEqual(box['center'][2],2)

    def test_point_fit_expands_slightly_without_ground_or_neighbour(self):
        import numpy as np
        from auto_labeling.geometry import fit_box_to_object_points
        selected={'id':'a','class':'Pedestrian','status':'accepted','center':[0,0,1],
                  'dimensions':[.6,.5,1.6],'yaw':0}
        neighbour={'id':'b','class':'Pedestrian','status':'accepted','center':[.72,0,1],
                   'dimensions':[.6,.5,1.6],'yaw':0}
        body=np.array([[x,y,z] for x in [-.2,0,.2] for y in [-.15,0,.15]
                       for z in [.3,.55,.8,1.05,1.3,1.55,1.75]])
        head=np.array([[x,y,z] for x in [-.12,0,.12] for y in [-.1,0,.1] for z in [1.88,1.96]])
        nearby=np.array([[.44,y,z] for y in [-.1,0,.1] for z in [.5,.9,1.3]])
        ground=np.array([[x,y,0] for x in [-.4,0,.4] for y in [-.3,0,.3]])
        result=fit_box_to_object_points(np.vstack([body,head,nearby,ground]),selected,[selected,neighbour],[0,0,1,0])
        self.assertTrue(result['changed'])
        self.assertGreater(result['dimensions'][2],1.6)
        self.assertLessEqual(result['dimensions'][2],2.04)
        self.assertLessEqual(result['dimensions'][0],.96)
        self.assertGreater(result['support_points'],len(body))

    def test_point_fit_never_shrinks_an_existing_oversized_dimension(self):
        import numpy as np
        from auto_labeling.geometry import fit_box_to_object_points
        box={'id':'a','class':'Pedestrian','status':'accepted','center':[0,0,1],
             'dimensions':[2.0,.5,1.6],'yaw':0}
        body=np.array([[x,y,z] for x in [-.8,0,.8] for y in [-.15,0,.15]
                       for z in [.3,.55,.8,1.05,1.3,1.55,1.75,1.9]])
        result=fit_box_to_object_points(body,box,[],[0,0,1,0])
        self.assertTrue(result['changed'])
        self.assertEqual(result['dimensions'][0],2.0)
        self.assertGreater(result['dimensions'][2],1.6)

    def test_analysis_csv_has_one_row_per_saved_box_and_point_count(self):
        import csv
        import numpy as np
        from auto_labeling.analysis_export import export_box_dataset
        with TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'cache';record='abc123';record_root=cache/'records'/record
            (record_root/'training/velodyne').mkdir(parents=True);(record_root/'proposals').mkdir()
            (record_root/'manifest.json').write_text(json.dumps({'source':'/data/sample.mcap'}))
            np.array([[0,0,1,1],[.1,0,1.2,1],[0,0,0,1]],dtype='<f4').tofile(record_root/'training/velodyne/000007.bin')
            (record_root/'proposals/000007.json').write_text(json.dumps({'stats':{'ground_plane':[0,0,1,0]}}))
            store=TeamStore(cache/'team.sqlite3');claim=store.claim(record,'alice','000007')
            box={'id':'manual-1','class':'Pedestrian','status':'accepted','center':[0,0,1],
                 'dimensions':[1,1,2],'yaw':0,'flags':['human_drawn']}
            rejected={**box,'id':'manual-2','status':'rejected'}
            store.save(record,'000007','alice',claim['token'],0,
                       {'frame':'000007','review_complete':True,'objects':[box,rejected]})
            result=export_box_dataset(cache,root/'analysis')
            self.assertEqual(result['boxes'],1)
            with open(result['path'],newline='') as handle:rows=list(csv.DictReader(handle))
            self.assertEqual(rows[0]['recording_name'],'sample.mcap')
            self.assertEqual(rows[0]['frame_number'],'7')
            self.assertEqual(rows[0]['box_id'],'manual-1')
            self.assertEqual(rows[0]['num_points'],'2')

    def test_bulk_fit_updates_retained_boxes_and_preserves_deleted_boxes(self):
        import numpy as np
        from auto_labeling.bulk_fit import apply_plan, backup_database, create_plan
        with TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'cache';record='abc123';record_root=cache/'records'/record
            for sub in ['points','proposals','reviews']:(record_root/sub).mkdir(parents=True,exist_ok=True)
            body=np.array([[x,y,z] for x in [-.2,0,.2] for y in [-.15,0,.15]
                           for z in [.3,.55,.8,1.05,1.3,1.55,1.75]])
            head=np.array([[x,y,z] for x in [-.12,0,.12] for y in [-.1,0,.1] for z in [1.88,1.96]])
            np.savez(record_root/'points/000007.npz',points=np.vstack([body,head]))
            (record_root/'proposals/000007.json').write_text(json.dumps({'stats':{'ground_plane':[0,0,1,0]}}))
            accepted={'id':'a','class':'Pedestrian','status':'accepted','center':[0,0,1],
                      'dimensions':[.6,.5,1.6],'yaw':0,'flags':[]}
            deleted={**accepted,'id':'d','status':'deleted','center':[3,0,1]}
            store=TeamStore(cache/'team.sqlite3');claim=store.claim(record,'alice','000007')
            store.save(record,'000007','alice',claim['token'],0,
                       {'frame':'000007','review_complete':True,'objects':[accepted,deleted]})
            recovery=root/'recovery';result=create_plan(cache,recovery/'plan.jsonl')
            self.assertEqual(result['changed_boxes'],1)
            backup_database(cache/'team.sqlite3',recovery/'before.sqlite3')
            applied=apply_plan(cache,recovery/'plan.jsonl')
            self.assertEqual(applied['changed_reviews'],1)
            updated,revision=store.read(record,'000007')
            self.assertEqual(revision,2)
            self.assertGreater(updated['objects'][0]['dimensions'][2],1.6)
            self.assertEqual(updated['objects'][1]['dimensions'],[.6,.5,1.6])
            self.assertEqual(updated['reviewer'],'bulk-point-fit')
            self.assertTrue((recovery/'before.sqlite3').exists())
            second=create_plan(cache,recovery/'second-plan.jsonl')
            self.assertEqual(second['changed_boxes'],0)
