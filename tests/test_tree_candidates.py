import unittest

import numpy as np

from auto_labeling.tree_candidates import classify_tree_subtrees


class TreeCandidateTests(unittest.TestCase):
    def profile(self):
        return {'count': 1, 'dimensions': {
            'length': {'q05': .4, 'q95': 1.0},
            'width': {'q05': .25, 'q95': .9},
            'height': {'q05': 1.37, 'q95': 1.85},
        }}

    def candidate(self, dimensions, ground_error):
        length, width, height = dimensions
        points = np.asarray([
            [x, y, z]
            for x in np.linspace(-length / 2, length / 2, 8)
            for y in np.linspace(-width / 2, width / 2, 4)
            for z in np.linspace(-height / 2, height / 2, 3)
        ])
        return {
            'points': points.tolist(),
            'cluster_labels': [0] * len(points),
            'clusters': [{
                'id': 'structure-0009', 'cluster': 0, 'center': [0, 0, 0],
                'dimensions': list(dimensions), 'yaw': 0,
                'ground_base_z': -height / 2 - ground_error,
            }],
        }

    def test_tree_exception_accepts_non_pedestrian_match_with_bounded_ground_error(self):
        pedestrian = {'id': 'ped-1', 'center': [0, 0, 0], 'dimensions': [.8, .6, 1.6], 'yaw': 0}
        structure = self.candidate([1.82, 1.18, 2.54], .26)
        accepted, _ = classify_tree_subtrees(
            structure, self.profile(),
            {'allow_pedestrian_tree_exception': True, 'tree_exception_ground_tolerance': 1.25},
            [pedestrian],
        )
        self.assertTrue(accepted[0]['accepted'])
        self.assertTrue(accepted[0]['automatic_tree_exception'])

    def test_exception_does_not_change_strict_default(self):
        pedestrian = {'id': 'ped-1', 'center': [0, 0, 0], 'dimensions': [.8, .6, 1.6], 'yaw': 0}
        structure = self.candidate([1.82, 1.18, 2.54], .26)
        accepted, _ = classify_tree_subtrees(structure, self.profile(), pedestrian_boxes=[pedestrian])
        self.assertFalse(accepted[0]['accepted'])
        self.assertIn('safe_pedestrian_reference_match', accepted[0]['reasons'])


if __name__ == '__main__':
    unittest.main()
