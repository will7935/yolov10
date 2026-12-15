"""An outside neighbour must not replace an observable G1 slot's exit evidence."""
import unittest

import numpy as np

from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker


POINTS = np.array([[20., 100.], [100., 100.], [20., 200.], [100., 200.]])
ROI = np.float32([[0, 0], [300, 0], [300, 300], [0, 300]])


def box(tid, x, y, state='filled'):
    return dict(class_name='wafer_slot_'+state, confidence=.95, track_id=tid,
                xyxy=[x-8, y-8, x+8, y+8])


class G1ExitIdentityGuardTests(unittest.TestCase):
    def make(self, formal=False):
        tracker = SlotGroupTracker(POINTS if formal else None, phase='unload',
            confirm_seconds=0, minimum_frames=1, unload_empty_minimum_frames=2,
            initialization_seconds=.1, geometry_initialization_seconds=.1,
            initialization_frames=2, visual_reversal_review_seconds=0,
            require_unload_event_before_numbering=True)
        seq = RoiGroupSequence(tracker, ROI, require_first_unload_event_for_g1=True)
        objects = [box(500+i, x, y) for i, (x, y) in enumerate(POINTS)]
        seq.update(objects, 0.)
        return seq, objects

    def test_visible_slot_preserves_candidate_before_four_frame_protection(self):
        for formal in (False, True):
            with self.subTest(formal=formal):
                seq, objects = self.make(formal)
                tracker = seq.tracker._provisional or seq.tracker
                before_points = tracker.points.copy()
                before_slots = list(tracker.slots)
                self.assertFalse(seq._discard_unconfirmed_initial_g1(.05,
                    objects+[box(900, -10, 100)]))
                self.assertIs(seq.tracker._provisional or seq.tracker, tracker)
                self.assertEqual(tracker.slots, before_slots)
                np.testing.assert_array_equal(tracker.points, before_points)
                self.assertEqual(seq.closed_groups, [])

    def test_other_three_slots_do_not_need_to_be_visible(self):
        seq, objects = self.make()
        self.assertFalse(seq._discard_unconfirmed_initial_g1(.05,
            [objects[0], box(900, -10, 100)]))
        self.assertIsNotNone(seq.tracker._provisional)

    def test_same_frame_empty_observation_still_confirms_unload(self):
        seq, objects = self.make()
        observed = [dict(objects[0], class_name='wafer_slot_empty'), *objects[1:], box(900, -10, 100)]
        for now in (.1, .2, .3):
            result = seq.update(observed, now)
            self.assertFalse(any(e['type']=='group_candidate_discarded' for e in result['new_group_events']))
        self.assertEqual(result['slot_numbering_status'], 'final')
        self.assertEqual(len(seq.all_events), 1)
        self.assertEqual(seq.all_events[0]['byte_track_id'], 500)
        self.assertAlmostEqual(seq.all_events[0]['time_upper'], .1)

    def test_missing_old_id_still_allows_nearby_exit_id(self):
        seq, objects = self.make()
        self.assertTrue(seq._discard_unconfirmed_initial_g1(.05,
            objects[1:]+[box(900, -10, 100)]))
        self.assertIsNone(seq.tracker._provisional)
        self.assertEqual(seq.tracker.group_id, 1)

    def test_same_id_actual_exit_is_not_suppressed(self):
        seq, objects = self.make()
        self.assertTrue(seq._discard_unconfirmed_initial_g1(.05,
            objects[1:]+[box(500, -10, 100)]))

    def test_distant_outside_id_still_cannot_discard_candidate(self):
        seq, objects = self.make()
        self.assertFalse(seq._discard_unconfirmed_initial_g1(.05,
            objects[1:]+[box(900, -100, 100)]))


if __name__ == '__main__':
    unittest.main()
