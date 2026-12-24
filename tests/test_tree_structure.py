import hashlib
import unittest

import numpy as np

from auto_labeling.tree_structure import build_tree_structure,validate_structure_config


class TreeStructureTests(unittest.TestCase):
    def sample(self):
        points=[]
        for z in np.linspace(.25,2.4,28):
            points.extend([[0.0,0.0,z],[.08,.02,z],[0.0,.08,z]])
        for z in np.linspace(.25,1.7,18):
            points.extend([[3.0,0.0,z],[3.08,.02,z]])
        return np.asarray(points,dtype=np.float32)

    def test_bottom_up_subtrees_are_deterministic_and_do_not_mutate_input(self):
        points=self.sample();before=hashlib.sha256(points.tobytes()).hexdigest()
        config={'voxel_size':.08,'parent_radius':.3,'cut_edge':.45,'min_cluster_points':4}
        first=build_tree_structure(points,config=config)
        second=build_tree_structure(points,config=config)
        self.assertGreater(first['stats']['nodes'],0)
        self.assertGreater(first['stats']['clusters'],0)
        self.assertEqual(first,second)
        self.assertEqual(before,hashlib.sha256(points.tobytes()).hexdigest())
        self.assertEqual(len(first['root_edges']),first['stats']['clusters'])

    def test_invalid_controls_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_structure_config({'parent_radius':0})
        with self.assertRaises(ValueError):
            validate_structure_config({'max_nodes':9000})


if __name__=='__main__':
    unittest.main()
