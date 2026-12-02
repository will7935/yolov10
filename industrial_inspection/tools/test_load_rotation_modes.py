"""A near-zero G1 mode requires real stable geometry and never widens later matches."""
import unittest
from unittest.mock import patch

import numpy as np

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.slot_perspective_numbering import SlotPerspectiveNumbering
from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence


REFERENCE = np.array([[100., 100.], [105., 165.], [200., 105.], [215., 170.]])
ROI = np.float32([[0, 0], [640, 0], [640, 480], [0, 480]])


class LoadRotationModeTests(unittest.TestCase):
    def make(self):
        return SlotPerspectiveNumbering(dict(image_size=[640, 480], homography=np.eye(3).tolist(),
            unload_to_load_clockwise_degrees=-31.82615583, angle_tolerance_degrees=25,
            maximum_error_ratio=.45, same_pose_mode=dict(enabled=True,
                angle_tolerance_degrees=10, maximum_error_ratio=.1)), (640, 480))

    def rotated(self, angle):
        radians = np.radians(angle)
        rotation = np.array([[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]])
        return (REFERENCE-REFERENCE.mean(0)) @ rotation + [300, 250]

    def review(self, matcher, points, now):
        return matcher.review_rotation_modes(REFERENCE, points, [10, 11, 12, 13], now,
            stable_seconds=.1, minimum_frames=2, stability_ratio=.1)

    def lock_same_pose(self, matcher):
        for now in (0., .05, .1):
            info = self.review(matcher, self.rotated(5.7), now)
        self.assertEqual(info['status'], 'locked')
        self.assertEqual(matcher.rotation_mode, 'same_pose')

    def test_near_zero_requires_stable_quartet_before_it_can_match(self):
        matcher = self.make()
        points = self.rotated(5.7)
        self.assertIsNone(matcher.match(REFERENCE, points)[0])
        self.review(matcher, points, 0.)
        self.assertIsNone(matcher.match(REFERENCE, points)[0])
        self.lock_same_pose(matcher)
        order, info = matcher.match(REFERENCE, points[[2, 0, 3, 1]])
        np.testing.assert_array_equal(order, [1, 3, 0, 2])
        self.assertEqual(info['expected_clockwise_degrees'], 0.)

    def test_locked_mode_cannot_switch_to_calibrated_angle(self):
        matcher = self.make()
        self.lock_same_pose(matcher)
        for now in (1., 1.05, 1.1):
            self.review(matcher, self.rotated(-31.826), now)
        self.assertEqual(matcher.rotation_mode, 'same_pose')
        self.assertIsNone(matcher.match(REFERENCE, self.rotated(-31.826))[0])

    def test_formal_three_point_mapping_commits_original_mode(self):
        matcher = self.make()
        matcher.lock_calibrated_mode(.2)
        for now in (1., 1.05, 1.1):
            self.review(matcher, self.rotated(5.7), now)
        self.assertEqual(matcher.rotation_mode, 'calibrated')
        self.assertIsNone(matcher.match(REFERENCE, self.rotated(5.7))[0])

    def test_arbitrary_angle_does_not_gain_an_unrestricted_fallback(self):
        matcher = self.make()
        for now in (0., .05, .1):
            info = self.review(matcher, self.rotated(25), now)
        self.assertEqual(info['status'], 'no_compatible_mode')
        self.assertIsNone(matcher.rotation_mode)
        self.assertIsNone(matcher.match(REFERENCE, self.rotated(25))[0])

    def test_motion_and_missing_frame_restart_confirmation(self):
        matcher = self.make()
        self.review(matcher, self.rotated(0), 0.)
        info = self.review(matcher, self.rotated(0)+[20, 0], .1)
        self.assertEqual(info['stable_frames'], 1)
        matcher.review_rotation_modes(REFERENCE, None, (), .15,
            stable_seconds=.1, minimum_frames=2, stability_ratio=.1)
        info = self.review(matcher, self.rotated(0), .2)
        self.assertEqual(info['stable_frames'], 1)
        self.assertIsNone(matcher.rotation_mode)

    def test_bad_shape_cannot_select_same_pose(self):
        matcher = self.make()
        points = self.rotated(0)
        points[3] += [30, -25]
        for now in (0., .05, .1):
            self.review(matcher, points, now)
        self.assertNotEqual(matcher.rotation_mode, 'same_pose')

    def test_ambiguous_physical_roles_wait_instead_of_using_default(self):
        matcher = self.make()
        def matches(*args, expected, **kwargs):
            order = np.array([0, 1, 2, 3] if expected else [2, 0, 3, 1])
            return order, dict(status='matched', error_ratio=.06, clockwise_degrees=expected)
        with patch.object(matcher, '_match', side_effect=matches):
            info = self.review(matcher, self.rotated(0), 0.)
        self.assertEqual(info['status'], 'ambiguous')
        self.assertIsNone(matcher.rotation_mode)
        self.assertEqual(matcher.match(REFERENCE, self.rotated(-31.826))[1]['status'],
                         'ambiguous_rotation_mode')

    def test_new_sequence_does_not_inherit_a_previous_video_mode(self):
        first = self.make()
        self.lock_same_pose(first)
        self.assertIsNone(self.make().rotation_mode)

    def test_overlapping_modes_with_the_same_roles_preserve_calibrated_mode(self):
        matcher = self.make()
        for now in (0., .05, .1):
            self.review(matcher, self.rotated(-8), now)
        self.assertEqual(matcher.rotation_mode, 'calibrated')

    def test_clearly_better_new_mode_must_finish_review_before_default_can_formalize(self):
        matcher = self.make()
        def matches(*args, expected, **kwargs):
            order = np.array([0, 1, 2, 3] if expected else [2, 0, 3, 1])
            return order, dict(status='matched', error_ratio=.3 if expected else .04,
                               clockwise_degrees=expected)
        with patch.object(matcher, '_match', side_effect=matches):
            self.review(matcher, self.rotated(0), 0.)
            self.assertEqual(matcher.match(REFERENCE, self.rotated(0))[1]['status'],
                             'confirming_rotation_mode')
            self.assertEqual(matcher.match_pair(REFERENCE, self.rotated(0), np.array([1., 0.]), ROI)[1]['status'],
                             'confirming_rotation_mode')

    def test_disabling_extra_mode_restores_original_rotation_gate(self):
        matcher = self.make()
        matcher.same_pose_enabled = False
        for now in (0., .05, .1):
            self.review(matcher, self.rotated(0), now)
        self.assertIsNone(matcher.rotation_mode)
        self.assertIsNone(matcher.match(REFERENCE, self.rotated(0))[0])

    def tracker(self, matcher, group_id=1):
        tracker = SlotGroupTracker(phase='load', group_id=group_id,
            initialization_seconds=.1, geometry_initialization_seconds=.1, initialization_frames=2)
        tracker._load_perspective_numbering = matcher
        tracker._load_numbering_reference = REFERENCE.copy()
        return tracker

    def objects(self):
        return [dict(class_name='wafer_slot_empty', confidence=.95, track_id=10+i,
            xyxy=[x-10, y-10, x+10, y+10]) for i, (x, y) in enumerate(self.rotated(5.7))]

    def test_three_real_and_local_crop_cannot_choose_mode(self):
        matcher = self.make()
        tracker = self.tracker(matcher)
        objects = self.objects()
        objects[3]['detection_source'] = 'local_crop'
        for now in (0., .05, .1):
            tracker._review_g1_load_rotation(objects, now, True, ROI)
        self.assertIsNone(matcher.rotation_mode)

    def test_only_g1_can_select_mode(self):
        matcher = self.make()
        tracker = self.tracker(matcher, group_id=2)
        for now in (0., .05, .1):
            tracker._review_g1_load_rotation(self.objects(), now, True, ROI)
        self.assertIsNone(matcher.rotation_mode)

    def test_tracker_update_reviews_admitted_quartet_and_later_groups_share_mode(self):
        matcher = self.make()
        tracker = self.tracker(matcher)
        for now in (0., .05, .1, .15, .2):
            tracker.update(self.objects(), now, roi_contour=ROI)
        self.assertEqual(matcher.rotation_mode, 'same_pose')
        self.assertIsNotNone(tracker.points)
        sequence = RoiGroupSequence(tracker, ROI, load_numbering_calibration=matcher)
        sequence._record_g1_load_layout(tracker.snapshot(), .2)
        later = sequence._new_tracker(2, phase='load')
        self.assertIs(later._load_perspective_numbering, matcher)
        self.assertIsNotNone(later._g1_load_numbering_reference)
        points = tracker.points[[2, 0, 3, 1]]+[10, 5]
        np.testing.assert_array_equal(later._load_reference_order(points), [1, 3, 0, 2])
        self.assertEqual(matcher.rotation_mode, 'same_pose')


if __name__ == '__main__':
    unittest.main()
