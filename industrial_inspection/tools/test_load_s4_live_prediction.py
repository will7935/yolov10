"""Formal inferred loading S4 follows reliable measured three-point motion."""
import unittest

import numpy as np

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection


class LoadS4LivePredictionTests(unittest.TestCase):
    def tracker(self):
        tracker = SlotGroupTracker(CENTERS, phase='load', confirm_seconds=0.,
            minimum_frames=2, load_hand_contact_seconds=0.)
        tracker.initialization['inferred_slot_ids'] = [4]
        tracker.slots[3].geometry_inferred = True
        return tracker

    def support(self, shift=(0., 0.)):
        return [detection(i, 'empty', CENTERS+shift, track_id=i) for i in (1, 2, 3)]

    def test_absolute_motion_updates_display_and_contact_without_drift(self):
        tracker = self.tracker()
        for now, shift in ((0., (0., 0.)), (.1, (8., 4.)), (.2, (8., 4.)), (.3, (14., 7.))):
            result = tracker.update(self.support(shift), now)
            slot = result['slots'][3]
            expected = CENTERS[3]+shift
            np.testing.assert_allclose(slot['center_xy'], expected, atol=.01)
            np.testing.assert_allclose(np.asarray(slot['temporary_contact_box_xyxy']).reshape(2, 2).mean(0),
                                       expected, atol=.01)
            self.assertEqual(slot['tracking_box_xyxy'], slot['temporary_contact_box_xyxy'])
            self.assertEqual(slot['last_valid_box_at'], now)
            self.assertEqual(slot['last_valid_box_source'], 'three_point_geometry')
        # An edge contact that misses the old box now reaches the moving S4 box.
        hand = {'class_name': 'hand', 'confidence': .95, 'xyxy': [221, 195, 238, 219]}
        for now in (.4, .5):
            result = tracker.update(self.support((14., 7.))+[hand], now)
        self.assertTrue(result['slots'][3]['prediction_contact']['pending'])
        self.assertEqual(result['slots'][3]['prediction_contact']['frames'], 2)

    def test_support_gap_holds_last_box_and_resumes_on_three_points(self):
        tracker = self.tracker()
        tracker.update(self.support(), 0.)
        before = tracker.update(self.support((8., 4.)), .1)['slots'][3]
        held = tracker.update(self.support((14., 7.))[:2], .2)['slots'][3]
        self.assertEqual(held['temporary_contact_box_xyxy'], before['temporary_contact_box_xyxy'])
        self.assertEqual(held['last_valid_box_at'], .1)
        resumed = tracker.update(self.support((14., 7.)), .3)['slots'][3]
        np.testing.assert_allclose(resumed['center_xy'], [214., 207.], atol=.01)
        self.assertEqual(resumed['last_valid_box_at'], .3)

    def test_occluded_third_support_cannot_refresh_prediction(self):
        tracker = self.tracker()
        tracker.update(self.support(), 0.)
        hand = {'class_name': 'hand', 'confidence': .95, 'xyxy': [82, 182, 136, 236]}
        result = tracker.update(self.support((8., 4.))+[hand], .1)
        self.assertFalse(result['transform_valid_this_frame'])
        self.assertEqual(result['slots'][3]['last_valid_box_at'], 0.)

    def test_real_detection_replaces_prediction_without_new_contact_eligibility(self):
        tracker = self.tracker()
        tracker.update(self.support(), 0.)
        real = detection(4, 'empty', CENTERS+[8., 4.], track_id=4)
        observed = tracker.update(self.support((8., 4.))+[real], .1)['slots'][3]
        self.assertFalse(observed['geometry_inferred'])
        self.assertEqual(observed['last_valid_box_source'], 'detection')
        missing = tracker.update(self.support((14., 7.)), .2)['slots'][3]
        self.assertEqual(missing['last_valid_box_at'], .1)

    def test_ordinary_real_slot_is_not_converted_to_inferred_s4(self):
        tracker = self.tracker()
        tracker.initialization['inferred_slot_ids'] = []
        tracker.slots[3].geometry_inferred = False
        result = tracker.update(self.support((8., 4.)), 0.)
        self.assertFalse(result['slots'][3]['geometry_inferred'])
        self.assertIsNone(result['slots'][3]['last_valid_box_xyxy'])


if __name__ == '__main__':
    unittest.main()
