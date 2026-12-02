"""The drawn three-point unload box must also be a usable contact area."""
import unittest

import numpy as np

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_template_reuse import ROI, box


class UnloadEntryPredictionContactTests(unittest.TestCase):
    def make(self):
        tracker = SlotGroupTracker(group_id=2, phase='unload', minimum_frames=2,
            confirm_seconds=0, initialization_seconds=.1, initialization_frames=2,
            geometry_initialization_seconds=.1, unload_entry_numbering_seconds=1.,
            load_hand_contact_seconds=0, load_hand_contact_min_frames=2,
            load_hand_contact_overlap_ratio=.03, load_hand_contact_competing_slot_enabled=False)
        tracker.start_incremental_entry(40.)
        objects = [box(i, 101+i) for i in range(3)]
        for obj in objects:
            obj['class_name'] = 'wafer_slot_filled'
        for now in (0., .05, .1, .15):
            result = tracker.update(objects, now, roi_contour=ROI)
        bounds = result['slots'][3]['tracking_box_xyxy']
        width, height = bounds[2]-bounds[0], bounds[3]-bounds[1]
        hand = dict(class_name='hand', confidence=.95, xyxy=[
            bounds[0]+.1*width, bounds[1]+.25*height,
            bounds[0]+.35*width, bounds[1]+.75*height])
        return tracker, objects, hand

    def test_contact_box_matches_display_while_real_box_size_is_unknown(self):
        tracker, objects, hand = self.make()
        self.assertIsNone(tracker.slots[3].box_size_wh)
        result = tracker.update([*objects, hand], .2, roi_contour=ROI)
        diagnostic = result['s4_contact_diagnostic']
        self.assertTrue(diagnostic['contact_accepted'])
        self.assertEqual(diagnostic['source'], 's4_box')
        self.assertEqual(diagnostic['contact_box_source'], 'entry_three_point_geometry')
        np.testing.assert_allclose(diagnostic['contact_box_xyxy'],
                                   result['slots'][3]['tracking_box_xyxy'], atol=.01)
        self.assertEqual(diagnostic['contact_count'], 1)
        self.assertEqual(result['slot_numbering_status'], 'provisional')

    def test_two_hits_survive_numbering_and_publish_one_unload(self):
        tracker, objects, hand = self.make()
        tracker.update([*objects, hand], .2, roi_contour=ROI)
        result = tracker.update([*objects, hand], .25, roi_contour=ROI)
        self.assertTrue(result['slots'][3]['load_contact_pending'])
        self.assertEqual(result['slots'][3]['last_confirmed_state'], 'filled')
        self.assertFalse(result['new_events'])
        for now in (.3, .4, .8):
            result = tracker.update(objects, now, roi_contour=ROI)
            self.assertFalse(result['new_events'])
        result = tracker.update(objects, 1.2, roi_contour=ROI)
        event, = result['new_events']
        self.assertEqual((event['slot_id'], event['action']), (4, 'unload'))
        self.assertEqual(event['hand_contact_frames'], 2)
        self.assertEqual(event['hand_contact_since'], .2)
        self.assertEqual(event['time_upper'], .3)
        self.assertTrue(event['recovered_before_initialization'])
        self.assertFalse(tracker.update(objects, 1.3, roi_contour=ROI)['new_events'])

    def test_a_missing_hit_does_not_join_separate_single_contacts(self):
        tracker, objects, hand = self.make()
        tracker.update([*objects, hand], .2, roi_contour=ROI)
        tracker.update(objects, .25, roi_contour=ROI)
        result = tracker.update([*objects, hand], .3, roi_contour=ROI)
        self.assertEqual(result['s4_contact_diagnostic']['contact_count'], 1)
        self.assertFalse(result['slots'][3]['load_contact_pending'])

    def test_unknown_measured_slot_does_not_borrow_a_prediction_size(self):
        tracker, _, hand = self.make()
        tracker.slots[3].geometry_inferred = False
        self.assertFalse(tracker._hand_contact(3, [hand]))
        self.assertNotIn('contact_box_source', tracker.s4_contact_diagnostic)

    def test_known_target_size_is_not_replaced_by_larger_neighbours(self):
        tracker, _, hand = self.make()
        tracker.slots[3].box_size_wh = (4., 4.)
        self.assertFalse(tracker._hand_contact(3, [hand]))

    def test_without_any_measured_size_no_contact_area_is_invented(self):
        tracker, _, hand = self.make()
        for slot in tracker.slots:
            slot.box_size_wh = None
        self.assertFalse(tracker._hand_contact(3, [hand]))

    def test_g1_provisional_tracker_uses_current_displayed_prediction(self):
        parent = SlotGroupTracker(group_id=1, phase='unload', minimum_frames=2,
            confirm_seconds=0, initialization_seconds=1., initialization_frames=2,
            load_hand_contact_seconds=0, load_hand_contact_min_frames=2,
            load_hand_contact_overlap_ratio=.03, load_hand_contact_competing_slot_enabled=False)
        objects = [box(i, 101+i) for i in range(3)]
        for obj in objects:
            obj['class_name'] = 'wafer_slot_filled'
        for now in (0., .05, .1, .15):
            result = parent.update(objects, now, roi_contour=ROI)
        provisional = parent._provisional
        self.assertTrue(provisional.slots[3].geometry_inferred)
        self.assertIsNone(provisional.slots[3].box_size_wh)
        bounds = provisional.snapshot()['slots'][3]['tracking_box_xyxy']
        hand = dict(class_name='hand', confidence=.95,
                    xyxy=[bounds[0]+2, bounds[1]+5, bounds[0]+8, bounds[3]-5])
        parent.update([*objects, hand], .2, roi_contour=ROI)
        result = parent.update([*objects, hand], .25, roi_contour=ROI)
        self.assertTrue(result['slots'][3]['load_contact_pending'])
        self.assertEqual(result['s4_contact_diagnostic']['contact_box_source'],
                         'entry_three_point_geometry')
        for now in (.3, .4, .8, 1.2):
            parent.update(objects, now, roi_contour=ROI)
        result = parent.update(objects, 1.6, roi_contour=ROI)
        event, = result['new_events']
        self.assertEqual((event['slot_id'], event['action']), (4, 'unload'))
        self.assertEqual(event['hand_contact_frames'], 2)


if __name__ == '__main__':
    unittest.main()
