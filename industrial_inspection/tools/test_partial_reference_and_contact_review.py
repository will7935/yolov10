"""Regression cases for partial references and reversible operation evidence."""
import unittest
import numpy as np

from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection


class PartialReferenceTests(unittest.TestCase):
    def make(self):
        tracker = SlotGroupTracker(CENTERS, phase='unload')
        tracker.byte_track_ids = [1, 2, 3, None]
        tracker.initialization.update(inferred_slot_ids=[4], numbering_reference_centers_xy=CENTERS.tolist())
        tracker.slots[3].geometry_inferred = True
        seq = RoiGroupSequence(tracker, [[0,0],[500,0],[500,500],[0,500]], use_previous_s4_layouts=True)
        seq._hands = []
        return seq, [detection(i, 'filled', track_id=i) for i in (1,2,3)]

    def record(self, seq, objects, times=(0.,.1,.2)):
        for now in times:
            seq.tracker.last_time = now
            seq._record_unload_layout({'slot_numbering_status':'final'}, now, objects)

    def test_three_real_slots_supply_marked_loading_fallback_only(self):
        seq, objects = self.make()
        self.record(seq, objects)
        self.assertFalse(seq._unload_layouts)
        load = seq._new_tracker(1, phase='load')
        np.testing.assert_allclose(load._load_numbering_reference, CENTERS)
        self.assertEqual(load.initialization['unload_reference']['measured_support'], 3)
        self.assertEqual(load.initialization['unload_reference']['inferred_slot_ids'], [4])
        self.assertFalse(seq._new_tracker(2, phase='unload')._s4_reference_layouts)

    def test_occlusion_or_unstable_support_cannot_establish_reference(self):
        for mode in ('hand','missing','motion'):
            seq, objects = self.make()
            if mode == 'hand':seq._hands = [dict(class_name='hand',xyxy=[80,80,120,120])]
            if mode == 'missing':objects = objects[:2]
            if mode == 'motion':objects[2] = detection(3,'filled',CENTERS+[[0,0],[0,0],[60,0],[0,0]],track_id=3)
            self.record(seq, objects)
            self.assertFalse(seq._partial_unload_layouts, mode)

    def test_full_real_template_takes_precedence(self):
        seq, objects = self.make()
        self.record(seq, objects)
        full = CENTERS+[4., 0.]
        seq._unload_layouts[1] = [full]
        np.testing.assert_allclose(seq._new_tracker(1, phase='load')._load_numbering_reference, full)

    def test_measurement_gap_does_not_complete_stable_reference(self):
        seq,objects = self.make()
        self.record(seq,objects,(0.,.1,1.))
        self.assertFalse(seq._partial_unload_layouts)


class PremappingOperationReviewTests(unittest.TestCase):
    def test_longer_entry_reversal_cancels_pair_without_changing_contact_rules(self):
        tracker = SlotGroupTracker(group_id=2, phase='unload', visual_reversal_review_seconds=.5)
        slot = tracker.slots[1]
        down = dict(slot_id=2, action='unload', **{'from':'filled','to':'empty'},
                    time_lower=36.9, time_upper=37.543765, confirmed_at=37.920819, byte_track_id=61)
        self.assertEqual(tracker._review_visual_events(slot, [], down, 37.920819), [])
        self.assertEqual(tracker._review_visual_events(slot, [], None, 38.5), [])
        up = dict(slot_id=2, action='load', **{'from':'empty','to':'filled'},
                  time_lower=38.78, time_upper=38.83652, confirmed_at=38.998115, byte_track_id=61)
        self.assertEqual(tracker._review_visual_events(slot, [], up, 38.998115), [])
        self.assertIsNone(slot.pending_visual_event)

    def test_real_early_contact_and_g1_keep_original_review_window(self):
        for group, contact in ((1,False),(2,True)):
            tracker = SlotGroupTracker(group_id=group, phase='unload', visual_reversal_review_seconds=.5)
            event = dict(slot_id=2, action='unload', **{'from':'filled','to':'empty'},
                         time_lower=1., time_upper=1.1, confirmed_at=1.2, byte_track_id=61,
                         recovered_before_initialization=False)
            if contact:event.update(reason='detected_after_hand_contact', hand_contact_since=1.)
            slot = tracker.slots[1]
            tracker._review_visual_events(slot, [], event, 1.2)
            self.assertNotIn('premapping_unload_review',event)
            self.assertEqual(len(tracker._review_visual_events(slot, [], None, 1.8)),1)


class GeometryContactReviewTests(unittest.TestCase):
    def make(self):
        tracker = SlotGroupTracker(CENTERS, group_id=4, phase='unload', confirm_seconds=0.,
            minimum_frames=2, load_hand_contact_min_frames=2, load_hand_contact_seconds=0.)
        tracker.initialization['inferred_slot_ids'] = [4]
        slot = tracker.slots[3]
        slot.geometry_inferred = slot.three_point_prediction_origin = True
        slot.box_size_wh = (40.,40.)
        slot.confirmed = 'filled'
        slot.confirmed_since = slot.evidence_time = 60.
        slot.load_contact_pending = slot.load_contact_can_infer = True
        slot.load_contact_count = 8
        slot.load_contact_since = 68.623754
        slot.load_contact_last_seen = 69.
        slot.load_contact_prediction_seen_at = 69.054673
        slot.last_valid_box_xyxy = [180.,180.,220.,220.]
        slot.last_valid_center_xy = (200.,200.)
        slot.last_valid_box_at = 68.408295
        tracker.last_time = 69.108538
        return tracker, slot

    def test_geometry_loss_retains_evidence_but_cannot_create_release(self):
        tracker,slot = self.make()
        tracker.reference_points[3] = tracker.reference_points[2]
        event,_ = tracker._observe_slot(slot,None,[],69.108538,True,None)
        self.assertIsNone(event)
        self.assertEqual(slot.load_contact_count,8)
        self.assertIsNone(slot.load_contact_released_at)
        self.assertIsNotNone(slot.contact_geometry_review)
        self.assertIsNone(slot.temporary_contact_box_xyxy)

    def test_recovered_same_geometry_resumes_original_evidence(self):
        tracker,slot = self.make()
        tracker._invalidate_slot_prediction(slot,'geometry_unavailable')
        slot.last_valid_box_xyxy = [180.,180.,220.,220.]
        slot.last_valid_center_xy = (200.,200.)
        slot.last_valid_box_at = 69.539
        tracker.last_time = 69.539
        event,_ = tracker._observe_slot(slot,None,[],69.539,True,None)
        self.assertIsNone(event)
        self.assertEqual(slot.load_contact_released_at,69.539)
        tracker.last_time = 70.078
        event,_ = tracker._observe_slot(slot,None,[],70.078,True,None)
        self.assertEqual(event['action'],'unload')
        self.assertEqual(event['hand_contact_frames'],8)
        self.assertEqual(event['time_upper'],69.539)

    def test_expiry_or_identity_loss_clears_contact(self):
        for identity in (False,True):
            tracker,slot = self.make()
            tracker._invalidate_slot_prediction(slot,'geometry_unavailable')
            if identity:tracker.identity_lost = True
            now = 69.2 if identity else 70.4
            tracker.last_time = now
            event,_ = tracker._observe_slot(slot,None,[],now,True,None)
            self.assertIsNone(event)
            self.assertFalse(slot.load_contact_pending)

    def test_different_recovery_position_cannot_inherit_contact(self):
        tracker,slot = self.make()
        tracker._invalidate_slot_prediction(slot,'geometry_unavailable')
        slot.last_valid_box_xyxy = [280.,180.,320.,220.]
        slot.last_valid_center_xy = (300.,200.)
        slot.last_valid_box_at = 69.539
        tracker.last_time = 69.539
        event,_ = tracker._observe_slot(slot,None,[],69.539,True,None)
        self.assertIsNone(event)
        self.assertFalse(slot.load_contact_pending)


if __name__ == '__main__':
    unittest.main()
