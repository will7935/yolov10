"""G1 provisional contact must survive a single unconfirmed filled frame."""
import unittest

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_template_reuse import REFERENCE, ROI, box


class G1ContactCancellationTests(unittest.TestCase):
    def make(self, *, provisional_only=True, unknown_before_contact=False):
        parent = SlotGroupTracker(group_id=1, phase='unload', minimum_frames=2,
            confirm_seconds=0, initialization_seconds=.1, initialization_frames=2,
            require_unload_event_before_numbering=provisional_only,
            load_hand_contact_seconds=0, load_hand_contact_min_frames=2,
            load_hand_contact_overlap_ratio=.03, load_hand_contact_competing_slot_enabled=False)
        objects = [box(i, 101+i) for i in range(4)]
        for obj in objects:
            obj['class_name'] = 'wafer_slot_filled'
        for now in (0., .05, .1, .15):
            parent.update(objects, now, roi_contour=ROI)
        provisional = parent._provisional if provisional_only else parent
        self.assertIsNotNone(provisional)
        if unknown_before_contact:
            provisional.slots[3].confirmed = 'unknown'
        point = provisional.points[3]
        hand = dict(class_name='hand', confidence=.95,
                    xyxy=[point[0]-5, point[1]-5, point[0]+5, point[1]+5])
        for now in (.2, .25):
            parent.update([*objects[:3], hand], now, roi_contour=ROI)
        self.assertTrue(provisional.slots[3].load_contact_pending)
        return parent, provisional, objects

    def test_single_full_frame_preserves_contact_for_later_empty_confirmation(self):
        parent, provisional, objects = self.make()
        parent.update(objects, .3, roi_contour=ROI)
        slot = provisional.slots[3]
        self.assertTrue(slot.load_contact_pending)
        self.assertEqual(slot.entry_contact_filled_frames, 1)
        parent.update(objects[:3], .35, roi_contour=ROI)
        self.assertEqual(slot.entry_contact_filled_frames, 0)
        empty = dict(objects[3], class_name='wafer_slot_empty')
        events = []
        for now in (.4, .45, .6):
            events.extend(parent.update([*objects[:3], empty], now, roi_contour=ROI)['new_events'])
        unloads = [event for event in events if event['action'] == 'unload']
        self.assertEqual(len(unloads), 1)
        self.assertEqual(unloads[0]['slot_id'], 4)

    def test_two_consecutive_full_frames_at_the_same_slot_cancel_contact(self):
        parent, provisional, objects = self.make()
        parent.update(objects, .3, roi_contour=ROI)
        self.assertTrue(provisional.slots[3].load_contact_pending)
        parent.update(objects, .35, roi_contour=ROI)
        self.assertFalse(provisional.slots[3].load_contact_pending)
        self.assertFalse(provisional.events)

    def test_unknown_baseline_retains_contact_through_a_single_full_frame(self):
        parent, provisional, objects = self.make(unknown_before_contact=True)
        slot = provisional.slots[3]
        self.assertEqual(slot.confirmation_source, 'unload_hand_contact_baseline')
        parent.update(objects, .3, roi_contour=ROI)
        self.assertTrue(slot.load_contact_pending)
        self.assertEqual(slot.entry_contact_filled_frames, 1)
        empty = dict(objects[3], class_name='wafer_slot_empty')
        events = []
        for now in (.35, .4, .6):
            events.extend(parent.update([*objects[:3], empty], now, roi_contour=ROI)['new_events'])
        unloads = [event for event in events if event['action'] == 'unload']
        self.assertEqual(len(unloads), 1)
        self.assertEqual(unloads[0]['slot_id'], 4)
        self.assertEqual(unloads[0]['from'], 'filled')

    def test_unknown_baseline_cancels_after_two_same_position_full_frames(self):
        parent, provisional, objects = self.make(unknown_before_contact=True)
        parent.update(objects, .3, roi_contour=ROI)
        parent.update(objects, .35, roi_contour=ROI)
        self.assertFalse(provisional.slots[3].load_contact_pending)
        self.assertFalse(provisional.events)

    def test_internally_numbered_g1_still_waiting_for_first_unload_is_reviewed(self):
        parent, tracker, objects = self.make(provisional_only=False)
        self.assertTrue(tracker._region_formal_numbering)
        self.assertIsNotNone(tracker.points)
        self.assertFalse(tracker.events)
        parent.update(objects, .3, roi_contour=ROI)
        self.assertTrue(tracker.slots[3].load_contact_pending)
        self.assertEqual(tracker.slots[3].entry_contact_filled_frames, 1)
        parent.update(objects, .35, roi_contour=ROI)
        self.assertFalse(tracker.slots[3].load_contact_pending)

    def test_missing_frame_breaks_the_full_confirmation_streak(self):
        parent, provisional, objects = self.make()
        parent.update(objects, .3, roi_contour=ROI)
        parent.update(objects[:3], .35, roi_contour=ROI)
        parent.update(objects, .4, roi_contour=ROI)
        self.assertTrue(provisional.slots[3].load_contact_pending)
        self.assertEqual(provisional.slots[3].entry_contact_filled_frames, 1)

    def test_displaced_full_observation_cannot_cancel_contact(self):
        parent, provisional, objects = self.make()
        shifted = REFERENCE.copy()
        shifted[3] += [-35, -30]
        wrong = box(3, 104, shifted)
        wrong['class_name'] = 'wafer_slot_filled'
        parent.update([*objects[:3], wrong], .3, roi_contour=ROI)
        self.assertTrue(provisional.slots[3].load_contact_pending)
        self.assertEqual(provisional.slots[3].entry_contact_filled_frames, 0)
        self.assertEqual(provisional.s4_contact_diagnostic['entry_s4_filled_confirmation'],
                         'entry_s4_filled_position_mismatch')

    def test_internally_numbered_contact_survives_displaced_full_and_fragmented_empty(self):
        parent, tracker, objects = self.make(provisional_only=False)
        tracker.minimum_frames = 4
        shifted = REFERENCE.copy()
        shifted[3] += [-35, -30]
        wrong = box(3, 104, shifted)
        wrong['class_name'] = 'wafer_slot_filled'
        parent.update([*objects[:3], wrong], .3, roi_contour=ROI)
        self.assertTrue(tracker.slots[3].load_contact_pending)
        empty = dict(objects[3], class_name='wafer_slot_empty')
        events = []
        for now in (.35, .4, .45):
            events.extend(parent.update([*objects[:3], empty], now, roi_contour=ROI)['new_events'])
        self.assertFalse(events)
        for now in (.5, .6, .7, .8, .9):
            events.extend(parent.update(objects[:3], now, roi_contour=ROI)['new_events'])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['slot_id'], 4)
        self.assertEqual(events[0]['reason'], 'hand_contact_inferred_unload')
        self.assertEqual(events[0]['time_upper'], .3)

    def test_local_crop_is_not_a_full_position_cancellation_vote(self):
        parent, provisional, objects = self.make()
        local = dict(objects[3], detection_source='local_crop')
        parent.update([*objects[:3], local], .3, roi_contour=ROI)
        self.assertTrue(provisional.slots[3].load_contact_pending)
        self.assertEqual(provisional.slots[3].entry_contact_filled_frames, 0)


if __name__ == '__main__':
    unittest.main()
