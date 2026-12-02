"""An unnumbered ROI outsider cannot occupy a real slot in a new carrier."""
import unittest
import numpy as np

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.slot_track_state import SlotTrackStateStore
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection


class UnloadEntryPositionReviewTests(unittest.TestCase):
    roi = np.float32([[0, 0], [300, 0], [300, 300], [0, 300]])

    def tracker(self, phase='unload'):
        tracker = SlotGroupTracker(group_id=2, phase=phase)
        tracker.start_incremental_entry(40.)
        tracker.track_store = SlotTrackStateStore(tracker, self.roi, edge_evidence_px=8.)
        return tracker

    def candidate(self, tracker, x, tid=160):
        points = CENTERS.copy()
        points[0] = [x, 100.]
        return tracker._candidates([detection(1, 'filled', points, track_id=tid)])[0]

    def test_existing_edge_band_is_allowed_but_outsider_is_not(self):
        tracker = self.tracker()
        inside, edge, outside = [self.candidate(tracker, x, tid) for x, tid in ((4.9,1),(-8.,2),(-17.2,3))]
        admitted, rejected = tracker._review_unload_entry_candidates([inside, edge, outside], self.roi)
        self.assertEqual([obj['track_id'] for obj in admitted], [1,2])
        self.assertEqual(rejected, {3})

    def test_current_outside_position_overrides_previously_admitted_position(self):
        tracker = self.tracker()
        tracker._entry_track_ids = [160]
        tracker._entry_points = [np.array([4.9, 100.])]
        admitted, rejected = tracker._review_unload_entry_candidates([self.candidate(tracker,-17.2)], self.roi)
        self.assertEqual(admitted, [])
        self.assertEqual(rejected, {160})
        # There is no persistent blacklist: a returning candidate is reviewed anew.
        admitted, rejected = tracker._review_unload_entry_candidates([self.candidate(tracker,4.9)], self.roi)
        self.assertEqual(len(admitted), 1)
        self.assertEqual(rejected, set())

    def test_outside_stored_position_cannot_survive_a_detection_gap(self):
        tracker = self.tracker()
        tracker._entry_track_ids = [160]
        tracker._entry_points = [np.array([-17.2, 100.])]
        self.assertEqual(tracker._review_unload_entry_candidates([], self.roi)[1], {160})

    def test_pruning_preserves_retained_states_and_remaps_their_events_once(self):
        tracker = self.tracker()
        tracker._entry_track_ids = [160,163,167,168]
        tracker._entry_points = list(CENTERS.copy())
        tracker._entry_seen_at = [1.]*4
        tracker._entry_support_since = [0.]*4
        tracker._entry_support_count = [3]*4
        tracker._initial_seen = set(range(4))
        kept = tracker.slots[1:]
        tracker._entry_events = [dict(slot_id=i, action='unload') for i in (1,2,3,4)]
        tracker._expire_entry_tracks(1.1, excluded_track_ids={160})
        self.assertEqual(tracker._entry_track_ids, [163,167,168])
        self.assertTrue(all(a is b for a,b in zip(tracker.slots, kept)))
        self.assertEqual(len({id(slot) for slot in tracker.slots}), 4)
        self.assertEqual([e['slot_id'] for e in tracker._entry_events], [1,2,3])
        self.assertEqual(tracker._initial_seen, {0,1,2})

    def test_loading_and_already_numbered_tracking_keep_existing_rules(self):
        tracker = self.tracker('load')
        outside = self.candidate(tracker,-17.2)
        self.assertEqual(tracker._review_unload_entry_candidates([outside],self.roi), ([outside],set()))
        tracker = SlotGroupTracker(CENTERS, group_id=2, phase='unload', confirm_seconds=0.)
        tracker.update([detection(i,'filled',track_id=i) for i in (1,2,3,4)],0.,roi_contour=self.roi)
        self.assertNotIn('entry_position_review',tracker.initialization)


if __name__ == '__main__':
    unittest.main()
