import unittest

from auto_labeling.box_carry import apply_carry_actions, carry_actions, carry_manual_boxes


def box(identifier, x=3.0, status='accepted', flags=None):
    return dict(id=identifier, center=[x, 1.0, 0.8], dimensions=[0.8, 0.6, 1.6],
                yaw=0.0, class_='Pedestrian', status=status, flags=flags or [])


class BoxCarryTests(unittest.TestCase):
    def test_only_accepted_manual_boxes_carry_as_pending(self):
        drawn = box('manual-1', flags=['human_drawn'])
        drawn['class'] = drawn.pop('class_')
        rejected = box('manual-2', 5.0, 'rejected', ['human_drawn'])
        rejected['class'] = rejected.pop('class_')
        previous = dict(review_complete=True, objects=[drawn, rejected])
        current = dict(review_complete=False, objects=[])
        result = carry_manual_boxes(current, previous)
        self.assertEqual([b['id'] for b in result['objects']], ['manual-1'])
        self.assertEqual(result['objects'][0]['status'], 'pending')
        self.assertIn('human_propagated', result['objects'][0]['flags'])
        self.assertEqual(drawn['status'], 'accepted')
        self.assertNotIn('human_propagated', drawn['flags'])

    def test_carried_box_is_kept_even_near_a_proposal_but_not_duplicated(self):
        drawn = box('manual-1', flags=['human_drawn'])
        drawn['class'] = drawn.pop('class_')
        proposal = box('box-0', 3.1, 'pending')
        proposal['class'] = proposal.pop('class_')
        previous = dict(review_complete=True, objects=[drawn])
        current = dict(review_complete=False, objects=[proposal])
        self.assertEqual([b['id'] for b in carry_manual_boxes(current, previous)['objects']],
                         ['box-0', 'manual-1'])
        self.assertEqual(len(carry_manual_boxes(current, previous)['objects']), 2)
        reviewed = dict(review_complete=True, objects=[])
        self.assertEqual(carry_manual_boxes(reviewed, previous)['objects'], [])

    def test_explicit_opt_out_prevents_carry_forward(self):
        drawn = box('manual-1', flags=['human_drawn'])
        drawn['class'] = drawn.pop('class_')
        drawn['propagate_to_next'] = False
        previous = dict(review_complete=True, objects=[drawn])
        current = dict(review_complete=False, objects=[])
        self.assertEqual(carry_manual_boxes(current, previous)['objects'], [])

    def test_update_reopens_matching_box_without_touching_other_objects(self):
        source = box('manual-1', 4.2, 'accepted', ['human_drawn'])
        source['class'] = source.pop('class_')
        previous = dict(frame='000250', revision=3, review_complete=True, objects=[source])
        carried = box('manual-1', 3.0, 'accepted', ['human_drawn', 'human_propagated'])
        carried['class'] = carried.pop('class_')
        proposal = box('box-0', 8.0, 'accepted')
        proposal['class'] = proposal.pop('class_')
        target = dict(frame='000251', review_complete=True, objects=[carried, proposal])
        result, changed = apply_carry_actions(target, carry_actions(previous, '000250'))
        self.assertEqual(changed, 1)
        self.assertFalse(result['review_complete'])
        self.assertEqual(result['objects'][0]['center'][0], 4.2)
        self.assertEqual(result['objects'][0]['status'], 'pending')
        self.assertEqual(result['objects'][1]['status'], 'accepted')

    def test_delete_only_removes_the_matching_manual_box(self):
        source = box('manual-1', status='deleted', flags=['human_drawn'])
        source['class'] = source.pop('class_')
        target_manual = box('manual-1', status='accepted', flags=['human_propagated'])
        target_manual['class'] = target_manual.pop('class_')
        target_proposal = box('box-0', status='accepted')
        target_proposal['class'] = target_proposal.pop('class_')
        previous = dict(frame='000250', revision=4, review_complete=True, objects=[source])
        result, changed = apply_carry_actions(
            dict(review_complete=True, objects=[target_manual, target_proposal]),
            carry_actions(previous))
        self.assertEqual(changed, 1)
        self.assertEqual(result['objects'][0]['status'], 'deleted')
        self.assertEqual(result['objects'][1]['status'], 'accepted')


if __name__ == '__main__':
    unittest.main()
