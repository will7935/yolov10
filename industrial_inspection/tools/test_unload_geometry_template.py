"""Position templates use real stable geometry, independently of state review."""
import unittest

import numpy as np

from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection


class UnloadGeometryTemplateTests(unittest.TestCase):
    def make(self):
        tracker = SlotGroupTracker(CENTERS, phase='unload')
        tracker.byte_track_ids = [1, 2, 3, 4]
        for slot in tracker.slots:
            slot.geometry_observed = True
            slot.observation = slot.confirmed = 'unknown'
        seq = RoiGroupSequence(tracker, [[0,0], [500,0], [500,500], [0,500]],
                               use_previous_s4_layouts=True)
        seq._hands = []
        objects = [detection(i, 'empty', track_id=i) for i in range(1, 5)]
        return seq, objects

    def record(self, seq, objects, now):
        seq.tracker.last_time = now
        seq._record_unload_layout({'slot_numbering_status': 'final'}, now, objects)

    def test_unknown_states_do_not_block_real_template_or_change_states(self):
        seq, objects = self.make()
        objects[3]['unload_state_review'] = dict(observation='unknown', reason='local_review_not_detected')
        for now in (0., .1):
            self.record(seq, objects, now)
            self.assertFalse(seq._unload_layouts)
        self.record(seq, objects, .2)
        np.testing.assert_allclose(seq._unload_layouts[1][0], CENTERS)
        loaded = seq._new_tracker(1, phase='load')
        np.testing.assert_allclose(loaded._load_numbering_reference, CENTERS)
        self.assertTrue(all(slot.confirmed == slot.observation == 'unknown' for slot in seq.tracker.slots))

    def test_hand_occlusion_breaks_consecutive_geometry_samples(self):
        seq, objects = self.make()
        for now in (0., .1):
            self.record(seq, objects, now)
        seq._hands = [dict(class_name='hand', xyxy=[80,80,120,120])]
        self.record(seq, objects, .2)
        self.assertFalse(seq._unload_layouts)
        seq._hands = []
        for now in (.3, .4):
            self.record(seq, objects, now)
            self.assertFalse(seq._unload_layouts)
        self.record(seq, objects, .5)
        self.assertIn(1, seq._unload_layouts)

    def test_missing_real_box_or_local_crop_cannot_complete_template(self):
        for mode in ('missing', 'crop', 'inferred'):
            with self.subTest(mode=mode):
                seq, objects = self.make()
                if mode == 'missing':
                    objects = objects[:3]
                elif mode == 'crop':
                    objects[3]['detection_source'] = 'local_crop'
                else:
                    seq.tracker.slots[3].geometry_inferred = True
                for now in (0., .1, .2, .3):
                    self.record(seq, objects, now)
                self.assertFalse(seq._unload_layouts)

    def test_position_motion_and_id_change_restart_stability(self):
        seq, objects = self.make()
        self.record(seq, objects, 0.)
        self.record(seq, objects, .1)
        seq.tracker.points = CENTERS+[20., 0.]
        self.record(seq, objects, .2)
        self.assertFalse(seq._unload_layouts)
        seq.tracker.byte_track_ids[0] = 90
        objects[0]['track_id'] = 90
        self.record(seq, objects, .3)
        self.record(seq, objects, .4)
        self.assertFalse(seq._unload_layouts)
        self.record(seq, objects, .5)
        self.assertIn(1, seq._unload_layouts)


if __name__ == '__main__':
    unittest.main()
