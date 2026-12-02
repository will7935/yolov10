"""Only a short, moving, pre-numbering visual round trip may be withdrawn."""
from copy import deepcopy
import unittest

import numpy as np

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.slot_track_state import SlotTrackStateStore


POINTS = np.float64([[200, 200], [300, 200], [200, 300], [300, 300]])
ROI = np.float32([[0, 0], [2000, 0], [2000, 2000], [0, 2000]])


class EntryMotionReversalTests(unittest.TestCase):
    def make(self, formal=False):
        self.tracker = SlotGroupTracker(POINTS if formal else None, phase='unload',
            minimum_frames=2, confirm_seconds=0., visual_reversal_review_seconds=.5)
        self.store = SlotTrackStateStore(self.tracker, ROI)
        self.tracker.track_store = self.store
        self.released = []

    def feed(self, now, state='filled', shift=0., *, one_moving=False, peer_state='filled',
             contact_supported=False):
        objects = []
        for index, point in enumerate(POINTS):
            x, y = point+(shift if index == 0 or not one_moving else 0.)
            observed = state if index == 0 else peer_state
            objects.append(dict(track_id=101+index, class_name='wafer_slot_'+observed,
                                confidence=.95, xyxy=[x-25, y-25, x+25, y+25]))
        self.store.observe(objects, now)
        record = self.store.tracks[101]
        slot = record['state']
        slot.slot_id = 3
        current = next((deepcopy(e) for e in record['events'] if e['confirmed_at'] == now), None)
        if current is not None:
            current.update(slot_id=3, group_id=1, phase='unload',
                expected_action=current['action'] == 'unload', reported_at=now,
                recovered_before_initialization=self.tracker.points is None)
            if contact_supported:
                current.update(reason='detected_after_hand_contact', hand_contact_since=now-.1)
        ready = self.tracker._review_visual_events(slot, [], current, now)
        self.released.extend(ready)
        return slot

    def early_unload(self, **kwargs):
        for index in range(9):
            now = index/10
            self.feed(now, 'filled' if index < 2 else 'empty', shift=index*10., **kwargs)

    def test_moving_round_trip_is_removed_and_later_real_unload_is_preserved(self):
        self.make()
        self.early_unload()
        for now in (.9, 1.):
            self.feed(now, shift=now*100)
        self.assertEqual(self.released, [])
        self.assertEqual(self.store.tracks[101]['events'], [])
        self.assertEqual(self.store.tracks[101]['state'].confirmed, 'filled')
        self.assertEqual(self.store.describe(101)['motion_reversal_reviews'][0]['reason'],
                         'entry_motion_visual_reversal')
        self.tracker.points = POINTS.copy()
        self.tracker.initialization['initialized_at'] = 1.1
        for now in (1.2, 1.3, 1.4, 1.5):
            self.feed(now, shift=100.)
        for now in (1.6, 1.7, 2.21):
            self.feed(now, 'empty', shift=100.)
        self.assertEqual([(e['action'], e['time_upper']) for e in self.released], [('unload', 1.6)])

    def test_confirmed_empty_without_return_is_released_at_its_original_time(self):
        self.make()
        self.early_unload()
        self.assertEqual(self.released, [])
        self.feed(1.51, 'empty', shift=80.)
        self.assertEqual([(e['action'], e['time_upper']) for e in self.released], [('unload', .2)])

    def test_one_moving_box_cannot_extend_review(self):
        self.make()
        self.early_unload(one_moving=True)
        self.feed(.81, 'empty', shift=80., one_moving=True)
        self.assertEqual([e['action'] for e in self.released], ['unload'])
        self.assertNotIn('entry_motion_review_seconds', self.released[0])

    def test_a_class_change_of_the_peer_is_not_common_motion_evidence(self):
        self.make()
        self.feed(0.)
        self.feed(.1)
        self.feed(.2, 'empty', shift=30., peer_state='empty')
        self.feed(.3, 'empty', shift=30., peer_state='empty')
        self.assertFalse(self.store.motion_evidence(101, .3))

    def test_formally_numbered_operations_keep_the_existing_review_window(self):
        self.make(formal=True)
        self.early_unload()
        for now in (.9, 1., 1.51):
            self.feed(now, shift=now*100)
        self.assertEqual([e['action'] for e in self.released], ['unload', 'load'])

    def test_reversal_after_stopping_is_not_removed_by_the_extended_window(self):
        self.make()
        for index in range(9):
            self.feed(index/10, 'filled' if index < 2 else 'empty', shift=min(index, 3)*10.)
        for now in (.9, 1., 1.51):
            self.feed(now, shift=30.)
        self.assertEqual([e['action'] for e in self.released], ['unload', 'load'])
        self.assertFalse(self.store.describe(101)['motion_reversal_reviews'])

    def test_single_return_frame_is_not_a_confirmed_round_trip(self):
        self.make()
        self.early_unload()
        self.feed(.9, shift=90.)
        self.feed(1., 'empty', shift=100.)
        self.feed(1.51, 'empty', shift=100.)
        self.assertEqual([e['action'] for e in self.released], ['unload'])

    def test_contact_supported_unload_keeps_the_existing_review_window(self):
        self.make()
        self.early_unload(contact_supported=True)
        self.feed(.81, 'empty', shift=80.)
        self.assertEqual([e['action'] for e in self.released], ['unload'])
        self.assertNotIn('entry_motion_review_seconds', self.released[0])

    def test_contact_supported_return_does_not_cancel_a_moving_visual_unload(self):
        self.make()
        self.early_unload()
        for now in (.9, 1., 1.51):
            self.feed(now, shift=now*100, contact_supported=True)
        self.assertEqual([e['action'] for e in self.released], ['unload', 'load'])
        self.assertFalse(self.store.describe(101)['motion_reversal_reviews'])

    def test_long_motion_round_trip_preserves_both_operations(self):
        self.make()
        self.early_unload()
        self.feed(1.51, 'empty', shift=150.)
        for now in (2., 2.1, 2.7):
            self.feed(now, shift=now*100.)
        self.assertEqual([e['action'] for e in self.released], ['unload', 'load'])


if __name__ == '__main__':
    unittest.main()
