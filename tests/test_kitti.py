import unittest
import numpy as np
from auto_labeling.kitti import label_line,calibration_text


class KittiTests(unittest.TestCase):
    def setUp(self):
        self.transform=np.array([[0,-1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]],dtype=float)
        self.p=np.array([[500,0,320,0],[0,500,180,0],[0,0,1,0]],dtype=float)
        self.box={'id':'test','class':'Pedestrian','center':[10,2,1],'dimensions':[4,2,2],'yaw':.3}

    def test_kitti_roundtrip_bottom_dimensions_yaw(self):
        line,meta=label_line(self.box,self.transform,self.p,(640,360))
        fields=line.split();self.assertEqual(len(fields),15)
        self.assertEqual(fields[0],'Pedestrian')
        nums=np.array(list(map(float,fields[1:])))
        np.testing.assert_allclose(nums[7:10],[2,2,4])
        # Mimic OpenPCDet KITTI conversion back into LiDAR centered cuboids.
        bottom=np.linalg.inv(self.transform)@np.r_[nums[10:13],1]
        center=bottom[:3];center[2]+=nums[7]/2
        np.testing.assert_allclose(center,self.box['center'],atol=1e-7)
        self.assertAlmostEqual(-(np.pi/2+nums[13]),self.box['yaw'],places=7)
        self.assertTrue(meta['image_visible'])
        self.assertGreater(nums[5],nums[3]);self.assertGreater(nums[6],nums[4])

    def test_outside_image_keeps_3d_box_explicitly(self):
        self.box['center']=[-10,2,1]
        line,meta=label_line(self.box,self.transform,self.p,(640,360))
        self.assertEqual(len(line.split()),15)
        self.assertFalse(meta['image_visible'])
        self.assertEqual(list(map(float,line.split()[4:8])),[-1]*4)

    def test_tilt_not_silently_flattened(self):
        with self.assertRaises(ValueError):label_line(self.box,np.eye(4),self.p,(640,360))

    def test_calibration_slots(self):
        lines=calibration_text(self.p,np.eye(3),self.transform).splitlines()
        self.assertEqual(len(lines),6)
        self.assertTrue(lines[2].startswith('P2:'))
        self.assertTrue(lines[4].startswith('R0_rect:'))
        self.assertTrue(lines[5].startswith('Tr_velo_to_cam:'))
        self.assertEqual(len(lines[5].split()),13)
