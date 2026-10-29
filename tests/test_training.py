import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from auto_labeling.training_data import scan_dataset
from auto_labeling.pointpillars_model import pillarize,targets
from auto_labeling.pointpillars_train import center_recall


class TrainingTests(unittest.TestCase):
    def frame(self,cache,record,frame,source,complete=True,status='accepted',class_name='Pedestrian'):
        root=cache/'kitti'/record
        for sub in ['ready','review_metadata','training/velodyne']:(root/sub).mkdir(parents=True,exist_ok=True)
        review={'frame':frame,'source_mcap':source,'review_complete':complete,'objects':[{'id':'b','class':class_name,'status':status,'center':[2,0,0],'dimensions':[.6,.5,1.7],'yaw':0}]}
        (root/'review_metadata'/f'{frame}.json').write_text(json.dumps(review));(root/'ready'/f'{frame}.json').write_text('{"revision":1}')
        np.array([[2,0,0,1]],dtype='<f4').tofile(root/'training/velodyne'/f'{frame}.bin')

    def test_snapshot_uses_ready_complete_and_mcap_zero_validation(self):
        with TemporaryDirectory() as tmp:
            cache=Path(tmp);self.frame(cache,'zero','000000','recording_0.mcap');self.frame(cache,'one','000000','recording_1.mcap',status='deleted');self.frame(cache,'one','000001','recording_1.mcap',class_name='Trees')
            for i in range(1,5):self.frame(cache,'zero',f'{i:06d}','recording_0.mcap')
            data=scan_dataset(cache);self.assertEqual(data['counts']['frames'],7);self.assertEqual(data['counts']['boxes'],5);self.assertEqual(data['counts']['excluded_labels'],{'Trees':1})
            self.assertEqual(len(data['validation']),1);self.assertEqual(data['validation'][0]['record'],'zero');self.assertEqual(len(data['train']),6)

    def test_noncomplete_ready_marker_is_rejected(self):
        with TemporaryDirectory() as tmp:
            cache=Path(tmp);self.frame(cache,'zero','000000','recording_0.mcap',complete=False);self.frame(cache,'one','000000','recording_1.mcap')
            with self.assertRaises(ValueError):scan_dataset(cache)

    def test_pillars_and_targets_have_expected_shape(self):
        points=np.array([[2,0,0,1],[2.1,.1,.2,.5],[500,0,0,0]],np.float32);features,coords,shape=pillarize(points)
        self.assertEqual(len(features),1);self.assertEqual(features[0].shape,(2,9));self.assertEqual(coords.shape,(1,2))
        heat,reg,mask,classes=targets([{'class_name':'Pedestrian','center':[2,0,0],'dimensions':[.6,.5,1.7],'yaw':0}])
        self.assertEqual(heat.shape[0],1);self.assertEqual(mask.sum(),1);self.assertEqual((classes==0).sum(),1)

    def test_center_recall_is_reported_separately_from_iou(self):
        box={'class_name':'Pedestrian','center':[2,0,0],'dimensions':[.6,.5,1.7],'yaw':0}
        near={**box,'center':[3.5,0,0]};result=center_recall([[near]],[[box]])
        self.assertEqual(result['recall_1m'],0);self.assertEqual(result['recall_2m'],1)


if __name__=='__main__':unittest.main()
