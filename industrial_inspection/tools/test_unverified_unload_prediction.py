"""An unverified fourth ID must not disable a stable three-point contact box."""
import unittest
import numpy as np
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker


POINTS = np.array([[417., 232.], [456., 296.], [535., 256.], [574., 320.]])
ROI = np.float32([[250, 120], [640, 210], [640, 400], [280, 330]])


def objects(review=True):
    result = []
    for i, (x, y) in enumerate(POINTS):
        obj = dict(class_name='wafer_slot_filled', confidence=.95, track_id=101+i,
                   xyxy=[x-30, y-22, x+30, y+22])
        if i == 3 and review:
            obj['unload_state_review'] = dict(observation='unknown', confidence=None,
                                              reason='local_review_not_detected')
        result.append(obj)
    return result


class UnverifiedUnloadPredictionTests(unittest.TestCase):
    def make(self, *, reviewed=True):
        tracker = SlotGroupTracker(phase='unload', group_id=1, minimum_frames=4,
            confirm_seconds=0., initialization_frames=2, initialization_seconds=1.,
            geometry_initialization_seconds=1., load_hand_contact_seconds=0.,
            load_hand_contact_min_frames=2, load_hand_contact_overlap_ratio=.03,
            load_hand_contact_competing_slot_enabled=False)
        for t in np.arange(0., .51, .05):
            tracker.update(objects(reviewed), float(t), roi_contour=ROI)
        return tracker

    def test_unverified_fourth_id_keeps_a_geometric_contact_box(self):
        tracker = self.make()
        p = tracker._provisional
        self.assertFalse(p.slots[3].geometry_inferred)
        self.assertFalse(p.slots[3].three_point_prediction_origin)
        self.assertEqual(p.slots[3].confirmed, 'unknown')
        self.assertIsNotNone(p.slots[3].unverified_prediction_box_xyxy)
        hand = dict(class_name='hand', confidence=.95, xyxy=[548., 302., 565., 325.])
        tracker.update(objects()+[hand], .55, roi_contour=ROI)
        result = tracker.update(objects()+[hand], .6, roi_contour=ROI)
        self.assertTrue(p.slots[3].load_contact_pending)
        self.assertEqual(p.slots[3].load_contact_count, 2)
        self.assertEqual(result['s4_contact_diagnostic']['contact_box_source'],
                         'three_point_unverified_detection')
        self.assertTrue(result['slots'][3]['position_is_prediction'])
        for t in (.65, .7, .8, 1., 1.2, 1.5, 2.):
            tracker.update(objects()[:3], t, roi_contour=ROI)
        self.assertEqual([(e['slot_id'], e['action']) for e in tracker.events], [(4, 'unload')])

    def test_visual_confirmation_takes_over_and_blocks_new_prediction_contacts(self):
        tracker = self.make()
        for t in (.55, .6, .65, .7, .75):
            tracker.update(objects(False), t, roi_contour=ROI)
        p = tracker._provisional
        self.assertEqual(p.slots[3].confirmed, 'filled')
        self.assertIsNone(p.slots[3].unverified_prediction_box_xyxy)
        self.assertFalse(p._is_hand_contact_slot(3))

    def test_support_dropout_holds_only_a_fresh_previously_verified_box(self):
        tracker = self.make()
        incomplete = objects()
        incomplete[1]['unload_state_review'] = dict(observation='unknown', reason='conflict')
        tracker.update(incomplete, .55, roi_contour=ROI)
        self.assertIsNotNone(tracker._provisional.slots[3].unverified_prediction_box_xyxy)
        tracker.update(incomplete, 1.4, roi_contour=ROI)
        self.assertIsNone((tracker._provisional or tracker).slots[3].unverified_prediction_box_xyxy)

    def test_no_new_qualification_on_an_already_formal_real_slot(self):
        tracker = self.make()
        p = tracker._provisional
        p._region_formal_numbering = True
        p.slots[3].unverified_prediction_box_xyxy = None
        p.update(objects(), .55, roi_contour=ROI)
        self.assertIsNone(p.slots[3].unverified_prediction_box_xyxy)
        self.assertFalse(p._is_hand_contact_slot(3))

    def test_moving_supports_cannot_open_contact_eligibility(self):
        tracker = self.make()
        moved = objects()
        for obj in moved[:3]:
            obj['xyxy'] = [v+15 if i % 2 == 0 else v for i, v in enumerate(obj['xyxy'])]
        tracker.update(moved, .55, roi_contour=ROI)
        self.assertIsNone(tracker._provisional.slots[3].unverified_prediction_box_xyxy)

    def test_group_reset_discards_the_unverified_prediction(self):
        tracker = self.make()
        tracker.reset_group(2)
        self.assertIsNone(tracker._provisional)
        self.assertTrue(all(s.unverified_prediction_box_xyxy is None for s in tracker.slots))


if __name__ == '__main__':
    unittest.main()
