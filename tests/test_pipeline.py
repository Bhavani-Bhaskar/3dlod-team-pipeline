import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
import numpy as np
from auto_labeling.mcap_io import pointcloud_array, frames, inspect_mcap
from auto_labeling.geometry import fit_box, ground_mask, cluster, propose, implausible_object_reason
from auto_labeling.tracking import Tracker
from auto_labeling.review import validate_review, export_verified
from auto_labeling.__main__ import write_json, validate_config

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT/'configs/default.json').read_text())

    def test_pointcloud_endian_organized_padding_and_intensity(self):
        for endian in ['<','>']:
            data = bytearray(2*72)
            dtype = np.dtype({'names':['intensity','x','y','z'], 'formats':[endian+'f4']*4,
                             'offsets':[0,4,12,16], 'itemsize':24})
            a = np.ndarray((2,2), dtype=dtype, buffer=data, strides=(72,24))
            for i,name in enumerate(['x','y','z','intensity']):
                a[name] = np.arange(4).reshape(2,2)+i*10
            msg=NS(fields=[NS(name=n, offset=dtype.fields[n][1], datatype=7,count=1) for n in dtype.names],
                   height=2,width=2,point_step=24,row_step=72,is_bigendian=endian=='>',data=data)
            points,names=pointcloud_array(msg)
            np.testing.assert_array_equal(points, np.arange(4)[:,None]+np.arange(4)[None,:]*10)
            self.assertEqual(names,['x','y','z','intensity'])
            msg.data=data[:10]
            with self.assertRaises(ValueError): pointcloud_array(msg)

    def test_oriented_box_recovers_rotated_cuboid(self):
        theta=.63
        xyz=np.array([[x,y,z] for x in [-2,2] for y in [-1,1] for z in [-.75,.75]])
        r=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
        xyz=xyz@r.T+[12,-4,2]
        b=fit_box(xyz)
        np.testing.assert_allclose(b['center'],[12,-4,2],atol=1e-6)
        np.testing.assert_allclose(b['dimensions'],[4,2,1.5],atol=1e-6)
        self.assertAlmostEqual(b['yaw'],theta)

    def test_ground_and_two_objects(self):
        rng=np.random.default_rng(1)
        ground=np.column_stack([rng.uniform(-10,20,10000),rng.uniform(-10,10,10000),rng.normal(-2,.01,10000)])
        a=rng.uniform([-1,-.5,-1.6],[1,.5,0],(900,3))+[6,3,0]
        b=rng.uniform([-1,-.5,-1.6],[1,.5,0],(900,3))+[12,-3,0]
        _,boxes,stats=propose(np.vstack([ground,a,b]),self.cfg)
        self.assertEqual(len(boxes),2)
        self.assertGreater(stats['ground_voxels'],1000)
        self.assertTrue(all(x['class']=='Pedestrian' and x['status']=='pending' for x in boxes))

    def test_empty_and_no_ground(self):
        _,boxes,stats=propose(np.empty((0,3)),self.cfg)
        self.assertEqual(boxes,[])
        self.assertIsNone(stats['ground_plane'])
        mask,plane=ground_mask(np.array([[0,0,1],[1,1,2]]),self.cfg['ground'])
        self.assertFalse(mask.any());self.assertIsNone(plane)

    def test_clustering_noise_and_separation(self):
        rng=np.random.default_rng(2)
        xyz=np.vstack([rng.normal(0,.08,(50,3)),rng.normal(3,.08,(50,3)),[[20,20,20]]])
        labels=cluster(xyz,self.cfg['clustering'])
        self.assertEqual(set(labels),{-1,0,1})
        self.assertEqual(labels[-1],-1)

    def test_shape_filter_keeps_supported_objects_and_removes_artifacts(self):
        for dimensions in ([.6,.4,1.8],[4,1.8,1.6],[2,.5,1.4],[.4,.3,4]):
            self.assertIsNone(implausible_object_reason(dimensions),dimensions)
        expected = {
            (5,4,.2): 'tiny_fragment',
            (4,.12,2): 'thin_vertical_plane',
            (10,4,3): 'no_supported_label_shape',
            (.2,.15,.25): 'tiny_fragment',
        }
        for dimensions,reason in expected.items():
            self.assertEqual(implausible_object_reason(dimensions),reason)

    def test_tracking_compensates_ego_translation(self):
        tracker=Tracker(self.cfg['tracking'])
        a=[dict(center=[10,0,0],dimensions=[4,2,1],flags=[])]
        tracker.update(a,10**9,np.eye(4))
        t=np.eye(4);t[0,3]=5
        b=[dict(center=[5,0,0],dimensions=[4,2,1],flags=[])]
        tracker.update(b,1100000000,t)
        self.assertEqual(a[0]['track_id'],b[0]['track_id'])
        self.assertEqual(b[0]['track_age'],2)
        c=[dict(center=[5,0,0],dimensions=[4,2,1],flags=[])]
        tracker.update(c,1200000000)
        self.assertIn('tracking_unavailable_no_pose',c[0]['flags'])

    def proposal(self):
        return dict(frame='000000',review_complete=False,objects=[dict(id='box-0000',center=[1,2,3],
                    dimensions=[4,2,1],yaw=0,**{'class':'unknown'},status='pending')])

    def test_review_validation_and_verified_only_export(self):
        proposal=self.proposal(); review=copy.deepcopy(proposal)
        review['review_complete']=True
        with self.assertRaises(ValueError):validate_review(review,proposal,self.cfg['classes'])
        review['objects'][0]['status']='accepted'
        with self.assertRaises(ValueError):validate_review(review,proposal,self.cfg['classes'])
        review['objects'][0]['class']='Car'
        checked=validate_review(review,proposal,self.cfg['classes'])
        with TemporaryDirectory() as tmp:
            root=Path(tmp)/'run';root.mkdir()
            for name in ['reviews','proposals','points']:(root/name).mkdir()
            write_json(root/'manifest.json',dict(source='synthetic.mcap',config=self.cfg,conventions={},frames=[{'frame':'000000'}]))
            write_json(root/'proposals/000000.json',proposal)
            np.savez_compressed(root/'points/000000.npz',points=np.zeros((1,3)))
            with self.assertRaises(ValueError):export_verified(root,Path(tmp)/'blocked')
            write_json(root/'reviews/000000.json',checked)
            export_verified(root,Path(tmp)/'verified')
            output=json.loads((Path(tmp)/'verified/labels/000000.json').read_text())
            self.assertEqual(output['objects'][0]['class'],'Car')
            checked['objects'][0]['status']='deleted'
            write_json(root/'reviews/000000.json',checked)
            export_verified(root,Path(tmp)/'deleted')
            self.assertEqual(json.loads((Path(tmp)/'deleted/labels/000000.json').read_text())['objects'],[])
        review['objects'][0]['dimensions'][0]=-1
        with self.assertRaises(ValueError):validate_review(review,proposal,self.cfg['classes'])

    def test_invalid_config(self):
        validate_config(self.cfg)
        self.cfg['sensor_to_processing'][0][0]=-1
        with self.assertRaises(ValueError):validate_config(self.cfg)

    def test_actual_mcap_cdr_roundtrip(self):
        from mcap_ros2.writer import Writer
        schema='''std_msgs/Header header
uint32 height
uint32 width
sensor_msgs/PointField[] fields
bool is_bigendian
uint32 point_step
uint32 row_step
uint8[] data
bool is_dense
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: sensor_msgs/PointField
string name
uint32 offset
uint8 datatype
uint32 count
'''
        xyz=np.array([[1,2,3],[4,5,6]],dtype='<f4')
        msg=dict(header=dict(stamp=dict(sec=1,nanosec=2),frame_id='laser'),height=1,width=2,
                 fields=[dict(name=n,offset=i*4,datatype=7,count=1) for i,n in enumerate(['x','y','z'])],
                 is_bigendian=False,point_step=12,row_step=24,data=xyz.tobytes(),is_dense=True)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'test.mcap'
            with open(p,'wb') as file:
                writer=Writer(file);s=writer.register_msgdef('sensor_msgs/msg/PointCloud2',schema)
                writer.write_message('/points',s,msg,log_time=1000000002,publish_time=1000000002)
                writer.finish()
            info=inspect_mcap(p)
            self.assertEqual(info['channels'][0]['messages'],1)
            points,meta=next(frames(p,'/points'))
            np.testing.assert_array_equal(points,xyz)
            self.assertEqual(meta['sensor_time_ns'],1000000002)


if __name__=='__main__':unittest.main()
