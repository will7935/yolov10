"""Reliable templates project missing roles and recheck a returned real quartet."""
import itertools
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.slot_load_position_review import LoadPositionReview
from industrial_inspection.tools.slot_perspective_numbering import SlotPerspectiveNumbering
from industrial_inspection.tools.slot_process_config import LOAD_NUMBERING_CALIBRATION_FILE
from industrial_inspection.tools.test_load_position_review import objects


REFERENCE = np.array([[120., 240.], [255., 265.], [155., 125.], [285., 165.]])
ROI = np.float32([[0, 0], [640, 0], [640, 480], [0, 480]])


def matcher():
    config = json.loads(Path(LOAD_NUMBERING_CALIBRATION_FILE).read_text(encoding='utf8'))
    config['homography'] = np.eye(3).tolist()
    config['image_size'] = [640, 480]
    return SlotPerspectiveNumbering(config, (640, 480))


class TemplateProjectionTests(unittest.TestCase):
    def test_every_missing_role_and_detection_order_projects_actual_template_corner(self):
        m = matcher()
        angle = np.radians(12.)
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        target = (REFERENCE-REFERENCE.mean(0)) @ rotation*1.03+REFERENCE.mean(0)+[8., -3.]
        for missing in range(4):
            for roles in itertools.permutations([i for i in range(4) if i != missing]):
                with self.subTest(missing=missing, roles=roles):
                    with patch('industrial_inspection.tools.slot_group_tracker.infer_fourth_parallelogram_candidates',
                               side_effect=AssertionError('Reliable template must not use a parallelogram')):
                        point, info = m.missing_load_point(REFERENCE, target[list(roles)], ROI)
                    self.assertIsNotNone(point, info)
                    np.testing.assert_allclose(point, target[missing], atol=1e-8)
                    self.assertEqual(info['missing_slot_id'], missing+1)
                    self.assertEqual(info['slot_ids_in_observation_order'], [i+1 for i in roles])

    def test_g1_projects_calibrated_rotation_without_a_loading_reference(self):
        m = matcher()
        angle = np.radians(m.rotation_degrees)
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        target = (REFERENCE-REFERENCE.mean(0)) @ rotation+REFERENCE.mean(0)
        point, info = m.missing_load_point(REFERENCE, target[[0, 2, 3]], ROI, same_load_pose=False)
        self.assertIsNotNone(point, info)
        np.testing.assert_allclose(point, target[1], atol=1e-8)
        self.assertEqual(info['missing_slot_id'], 2)

    def test_unreliable_triangle_does_not_promote_a_worse_corner(self):
        reference = np.array([[406.53735,237.33643], [504.77368,301.28885],
                              [454.39133,219.17325], [555.66957,266.79980]])
        observed = np.array([[449.2689,293.2544], [471.2787,246.5723], [573.6104,285.4311]])
        config = json.loads(Path(LOAD_NUMBERING_CALIBRATION_FILE).read_text(encoding='utf8'))
        point, info = SlotPerspectiveNumbering(config,(640,480)).missing_load_point(reference, observed, ROI)
        self.assertIsNone(point)
        self.assertEqual(info['status'], 'no_compatible_corner')
        self.assertTrue(info['candidates'])

    def test_valid_rotation_uses_original_three_point_error_limit(self):
        reference = np.array([[446.81, 294.86], [565.20, 335.80],
                              [485.21, 261.81], [568.19, 283.24]])
        observed = np.array([[481.74, 261.41], [458.07, 306.13], [598.68, 300.69]])
        config = json.loads(Path(LOAD_NUMBERING_CALIBRATION_FILE).read_text(encoding='utf8'))
        point, info = SlotPerspectiveNumbering(config, (640, 480)).missing_load_point(
            reference, observed, ROI)
        self.assertIsNotNone(point, info)
        self.assertEqual(info['slot_ids_in_observation_order'], [3, 1, 4])
        self.assertEqual(info['missing_slot_id'], 2)
        self.assertGreater(info['error_ratio'], .1)

    def test_formal_inferred_corner_refreshes_with_known_roles(self):
        for index in range(4):
            with self.subTest(slot_id=index+1):
                t = SlotGroupTracker(REFERENCE, phase='load', group_id=2)
                t._load_perspective_numbering = matcher()
                t._g1_load_numbering_reference = REFERENCE.copy()
                t.initialization['inferred_slot_ids'] = [index+1]
                t.slots[index].geometry_inferred = True
                t.byte_track_ids = [10, 11, 12, 13]
                t.byte_track_ids[index] = None
                target = REFERENCE+[14., -9.]
                raw = objects(target)
                support = {i: i for i in range(4) if i != index}
                t.points = target.copy()
                t.points[index] = REFERENCE[index]
                t.transform_valid_this_frame = False
                t._refresh_inferred_load_position(raw, support, support, [], 1., ROI)
                np.testing.assert_allclose(t.points[index], target[index], atol=1e-8)
                np.testing.assert_allclose(t.reference_points[index], target[index], atol=1e-8)
                self.assertIn(index, t._predicted_indices)
                self.assertIsNone(t.byte_track_ids[index])

    def test_three_point_group_keeps_only_its_original_predicted_corner(self):
        t = SlotGroupTracker(REFERENCE, phase='load', group_id=2)
        t.byte_track_ids = [10, None, 12, 13]
        t.initialization['inferred_slot_ids'] = [2]
        t.slots[1].geometry_inferred = True
        for slot in t.slots:
            slot.box_size_wh = (32., 28.)
        raw = objects(REFERENCE)
        matches = {0: 0, 2: 2}
        t.last_time = 1.
        t._update_load_contact_boxes(raw, matches, matches, [], 1., True, ROI)
        t._update_formal_load_predictions(raw, matches, [], 1., True, ROI)
        self.assertFalse(t._formal_load_template.targets)
        predicted = [s['slot_id'] for s in t.snapshot()['slots'] if s['position_is_prediction']]
        self.assertEqual(predicted, [2])

    def test_only_real_quartet_can_establish_a_translated_group_pose(self):
        m = matcher()
        target = REFERENCE+[140., 0.]
        self.assertIsNone(m.match(REFERENCE, target, same_load_pose=True)[0])
        order, info = m.match(REFERENCE, target, same_load_pose=True, establish_pose=True)
        self.assertEqual(order.tolist(), [0, 1, 2, 3])
        self.assertEqual(info['pose_anchor'], 'current_real_quartet')
        self.assertIsNone(m.match(REFERENCE, target, same_load_pose=True,
            establish_pose=True, inferred_indices=(3,))[0])


class InferredQuartetReviewTests(unittest.TestCase):
    def setUp(self):
        self.t = SlotGroupTracker(REFERENCE, phase='load', group_id=2)
        self.t._load_perspective_numbering = matcher()
        self.t._g1_load_numbering_reference = REFERENCE.copy()
        self.t._g1_load_reference_inferred_slot_ids = ()
        self.t.byte_track_ids = [None, 10, 12, 13]
        self.t.initialization['inferred_slot_ids'] = [1]
        self.t.slots[1].confirmed = 'filled'
        self.real_slot = self.t.slots[1]
        self.review = LoadPositionReview(REFERENCE)
        self.raw = objects(REFERENCE, ids=(10, 11, 12, 13))

    def step(self, raw, now):
        return self.review.review(self.t, raw, {}, [], now, 40., ROI)

    def test_quartet_review_remaps_real_state_and_events_by_identity(self):
        self.t.events = [dict(slot_id=2, byte_track_id=10, action='load'),
                         dict(slot_id=1, byte_track_id=None, action='load')]
        self.step(self.raw, 1.)
        self.assertEqual(self.t.byte_track_ids, [None, 10, 12, 13])
        self.step(self.raw, 1.05)
        self.assertEqual(self.t.byte_track_ids, [10, 11, 12, 13])
        self.assertIs(self.t.slots[0], self.real_slot)
        self.assertEqual(self.t.slots[0].confirmed, 'filled')
        self.assertEqual(self.t.events, [dict(slot_id=1, byte_track_id=10, action='load')])
        self.assertEqual(self.t.initialization['inferred_slot_ids'], [2])
        self.assertEqual(self.review.diagnostic['discarded_prediction_events'], 1)

    def test_unchanged_roles_preserve_predicted_contact_evidence(self):
        self.t.byte_track_ids = [10, None, 12, 13]
        self.t.initialization['inferred_slot_ids'] = [2]
        predicted = self.t.slots[1]
        self.t.events = [dict(slot_id=2, byte_track_id=None, action='load')]
        self.step(self.raw, 1.)
        self.step(self.raw, 1.05)
        self.assertIs(self.t.slots[1], predicted)
        self.assertEqual(len(self.t.events), 1)
        self.assertEqual(self.t.byte_track_ids, [10, 11, 12, 13])

    def test_lost_anchor_or_conflict_resets_two_frame_confirmation(self):
        self.step(self.raw, 1.)
        self.step(self.raw[:3], 1.05)
        self.step(self.raw, 1.1)
        self.assertEqual(self.t.byte_track_ids, [None, 10, 12, 13])
        self.raw[1]['conflict'] = True
        self.step(self.raw, 1.15)
        self.raw[1]['conflict'] = False
        self.step(self.raw, 1.2)
        self.assertEqual(self.t.byte_track_ids, [None, 10, 12, 13])
        self.step(self.raw, 1.25)
        self.assertEqual(self.t.byte_track_ids, [10, 11, 12, 13])


if __name__ == '__main__':
    unittest.main()
