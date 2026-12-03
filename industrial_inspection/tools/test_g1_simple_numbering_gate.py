"""Reject weak G1 loading geometry without adding a publication delay."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from industrial_inspection.tools import slot_process_config as config
from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.slot_perspective_numbering import SlotPerspectiveNumbering
import industrial_inspection.tools.test_load_rotation_modes as rotation_tests


ROI = np.float32([[0, 0], [640, 0], [640, 480], [0, 480]])


class G1SimpleNumberingGateTests(unittest.TestCase):
    def test_video17_weak_triplet_does_not_lock_mode_or_lose_its_candidate(self):
        calibration = json.loads(Path(config.LOAD_NUMBERING_CALIBRATION_FILE).read_text(encoding='utf-8'))
        matcher = SlotPerspectiveNumbering(calibration, (640, 480))
        reference = np.array([[409.88, 259.335], [528.845, 318.425],
                              [468.455, 232.675], [565.175, 275.695]])
        points = np.array([[519.419, 310.88], [608.077, 356.737],
                           [456.055, 224.803], [546.788, 269.656]])
        tracker = SlotGroupTracker(phase='load')
        tracker._load_numbering_reference = reference
        tracker._load_perspective_numbering = matcher
        self.assertIsNotNone(matcher.match(reference, points, inferred_indices={1})[0])
        original = points.copy()
        self.assertIsNone(tracker._load_reference_order(points, inferred_indices={1}))
        info = tracker.initialization['perspective_load_numbering']
        self.assertEqual(info['status'], 'g1_three_point_layout_mismatch')
        self.assertGreater(info['error_ratio'], .15)
        self.assertEqual(info['maximum_error_ratio'], .15)
        self.assertIsNone(matcher.rotation_mode)
        np.testing.assert_array_equal(points, original)

    def test_error_gate_is_only_for_g1_three_measured_slots(self):
        matcher = rotation_tests.LoadRotationModeTests().make()
        for group, measured, accepted in ((1, 3, False), (1, 4, True), (2, 3, True)):
            with self.subTest(group=group, measured=measured):
                tracker = SlotGroupTracker(phase='load', group_id=group)
                tracker._load_perspective_numbering = matcher
                tracker._load_numbering_reference = tracker._g1_load_numbering_reference = rotation_tests.REFERENCE
                with patch.object(matcher, 'match', return_value=(np.arange(4),
                        dict(status='matched', measured_support=measured, error_ratio=.2))):
                    result = tracker._load_reference_order(rotation_tests.REFERENCE,
                        inferred_indices={3} if measured == 3 else ())
                self.assertEqual(result is not None, accepted)

    def test_strong_triplet_is_still_allowed(self):
        fixture = rotation_tests.LoadRotationModeTests()
        matcher = fixture.make()
        tracker = SlotGroupTracker(phase='load')
        tracker._load_perspective_numbering = matcher
        tracker._load_numbering_reference = rotation_tests.REFERENCE
        order = tracker._load_reference_order(fixture.rotated(-31.826), inferred_indices={3})
        self.assertIsNotNone(order)

    def test_confirmed_unload_releases_g1_while_other_slots_are_obscured(self):
        points = np.array([[100., 100.], [100., 200.], [200., 100.], [200., 200.]])
        tracker = SlotGroupTracker(points, phase='unload', confirm_seconds=0., minimum_frames=2)
        sequence = RoiGroupSequence(tracker, ROI, require_first_unload_event_for_g1=True)
        objects = [dict(class_name='wafer_slot_filled', confidence=.95, track_id=101+i,
            xyxy=[x-15, y-15, x+15, y+15]) for i, (x, y) in enumerate(points)]
        for now in (0., .05):
            result = sequence.update(objects, now)
            self.assertEqual(result['slot_numbering_status'], 'provisional')
        objects[0] = {**objects[0], 'class_name': 'wafer_slot_empty'}
        hand = dict(class_name='hand', confidence=.95, xyxy=[180, 80, 220, 220])
        for now in (.1, .15):
            result = sequence.update(objects+[hand], now)
        self.assertEqual(result['slot_numbering_status'], 'final')
        self.assertFalse(sequence._initial_g1_waiting_for_unload())
        event, = result['new_events']
        self.assertEqual((event['slot_id'], event['action']), (1, 'unload'))
        self.assertAlmostEqual(event['confirmed_at'], .15)


if __name__ == '__main__':
    unittest.main()
