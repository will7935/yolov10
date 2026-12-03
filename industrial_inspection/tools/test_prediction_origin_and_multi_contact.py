"""Prediction provenance survives real recovery; multi-slot hands stay unambiguous."""
import unittest
import numpy as np
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection
import industrial_inspection.tools.test_unload_entry_prediction_contact as entry_tests


class PredictionOriginTests(unittest.TestCase):
    def test_three_point_origin_is_retained_after_real_box_and_reset_for_new_group(self):
        tracker,objects,hand=entry_tests.UnloadEntryPredictionContactTests().make()
        slot=tracker.slots[3]
        self.assertTrue(slot.three_point_prediction_origin)
        point=np.array(tracker._entry_points[3])
        real=dict(class_name='wafer_slot_filled',confidence=.95,track_id=104,
            xyxy=[point[0]-16,point[1]-14,point[0]+16,point[1]+14])
        tracker.update(objects+[real],.2)
        self.assertFalse(slot.geometry_inferred)
        self.assertTrue(slot.three_point_prediction_origin)
        self.assertTrue(tracker._is_hand_contact_slot(3))
        tracker.reset_group(3)
        self.assertFalse(any(s.three_point_prediction_origin for s in tracker.slots))

    def test_real_slot_with_no_prediction_origin_remains_ineligible(self):
        tracker=SlotGroupTracker(CENTERS,phase='unload')
        tracker._hand_contact_index=lambda:0
        self.assertFalse(tracker._is_hand_contact_slot(0))


class MultiInferredContactTests(unittest.TestCase):
    def tracker(self):
        tracker=SlotGroupTracker(CENTERS,phase='load',load_hand_contact_seconds=0.,
            load_hand_contact_competing_slot_enabled=False)
        tracker.initialization['inferred_slot_ids']=[3,4]
        for i,slot in enumerate(tracker.slots):
            slot.geometry_inferred=i in (2,3)
            slot.box_size_wh=(40.,40.)
        return tracker

    def test_two_inferred_slots_are_both_eligible(self):
        tracker=self.tracker()
        self.assertTrue(tracker._is_hand_contact_slot(2))
        self.assertTrue(tracker._is_hand_contact_slot(3))
        self.assertFalse(tracker._is_hand_contact_slot(0))

    def test_one_hand_at_s3_cannot_count_for_s4(self):
        tracker=self.tracker()
        hand=dict(confidence=.95,xyxy=[85,185,115,215])
        self.assertTrue(tracker._hand_contact(2,[hand]))
        self.assertFalse(tracker._hand_contact(3,[hand]))

    def test_hand_covering_two_centers_is_rejected_for_both(self):
        tracker=self.tracker()
        hand=dict(confidence=.95,xyxy=[85,185,215,215])
        self.assertFalse(tracker._hand_contact(2,[hand]))
        self.assertFalse(tracker._hand_contact(3,[hand]))

    def test_two_different_hands_can_have_two_different_targets(self):
        tracker=self.tracker()
        hands=[dict(confidence=.95,xyxy=[x-15,185,x+15,215]) for x in (100,200)]
        self.assertTrue(tracker._hand_contact(2,hands))
        self.assertTrue(tracker._hand_contact(3,hands))

    def test_equal_edge_overlap_cannot_choose_an_arbitrary_target(self):
        tracker=self.tracker()
        hand=dict(confidence=.95,xyxy=[105,182,195,195])
        self.assertFalse(tracker._hand_contact(2,[hand]))
        self.assertFalse(tracker._hand_contact(3,[hand]))


if __name__=='__main__':unittest.main()
