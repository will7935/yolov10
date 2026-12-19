"""Admission bounds must reject shifted layouts even when their shape is exact."""
import unittest
from unittest.mock import patch
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np

from industrial_inspection.tools.slot_perspective_numbering import SlotPerspectiveNumbering
from industrial_inspection.tools.slot_template_limits import TemplateMatchLimits
from industrial_inspection.tools.slot_template_reuse import match_excluded_triplet
from industrial_inspection.tools import slot_process_config as process_config
from industrial_inspection.tools.test_slot_template_reuse import REFERENCE, ROI, box, numbering


class TemplateLimitsTests(unittest.TestCase):
    def matcher(self, **limits):
        return SlotPerspectiveNumbering(dict(image_size=[640, 480],
            homography=np.eye(3).tolist(), unload_to_load_clockwise_degrees=-30),
            (640, 480), matching_config={'template_matching': {'same_phase': limits}})

    def test_center_gate_rejects_perfect_but_shifted_shape(self):
        matcher = self.matcher(maximum_center_shift_ratio=.5)
        order, info = matcher.match(REFERENCE, REFERENCE+[0, -60], same_load_pose=True)
        self.assertIsNone(order)
        self.assertEqual(info['status'], 'center_shift_mismatch')
        self.assertGreater(info['center_shift_ratio'], .5)
        order, _ = self.matcher(maximum_center_shift_ratio=None).match(
            REFERENCE, REFERENCE+[0, -60], same_load_pose=True)
        self.assertIsNotNone(order)

    def test_small_translation_passes_and_resolution_does_not_change_ratio(self):
        matcher = self.matcher()
        order, info = matcher.match(REFERENCE, REFERENCE+[8, -3], same_load_pose=True)
        self.assertIsNotNone(order)
        doubled = self.matcher()
        doubled.image_size = np.array([1280., 960.])
        _, scaled = doubled.match(REFERENCE*2, (REFERENCE+[8, -3])*2, same_load_pose=True)
        self.assertAlmostEqual(info['center_shift_ratio'], scaled['center_shift_ratio'])

    def test_inferred_point_cannot_fake_center_of_measured_fit(self):
        current = REFERENCE+[0, -60]
        current[3] += [0, 240]  # Artificially restore the four-point arithmetic center.
        order, info = self.matcher(maximum_center_shift_ratio=.5).match(REFERENCE, current,
            inferred_indices={3}, same_load_pose=True)
        self.assertIsNone(order)
        self.assertEqual(info['status'], 'center_shift_mismatch')

    def test_rotation_and_scale_are_configurable(self):
        angle = np.radians(15.)
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        current = (REFERENCE-REFERENCE.mean(0)) @ rotation+REFERENCE.mean(0)
        self.assertIsNotNone(self.matcher().match(REFERENCE, current, same_load_pose=True)[0])
        _, info = self.matcher(angle_tolerance_degrees=10).match(REFERENCE, current, same_load_pose=True)
        self.assertEqual(info['status'], 'rotation_mismatch')
        current = (REFERENCE-REFERENCE.mean(0))*1.2+REFERENCE.mean(0)
        _, info = self.matcher(maximum_scale=1.1).match(REFERENCE, current, same_load_pose=True)
        self.assertEqual(info['status'], 'scale_mismatch')

    def test_same_phase_angle_limits_are_directional(self):
        matcher = self.matcher()
        self.assertEqual(matcher.same_phase_limits.angle_tolerance_degrees, 25.)
        self.assertEqual(matcher.same_phase_limits.counterclockwise_angle_tolerance_degrees, 35.)
        self.assertEqual(matcher.same_phase_limits.maximum_center_shift_ratio, 1.)
        for angle, accepted in ((-34., True), (24., True), (-36., False), (26., False)):
            with self.subTest(angle=angle):
                radians = np.radians(angle)
                rotation = np.array([[np.cos(radians), np.sin(radians)],
                                     [-np.sin(radians), np.cos(radians)]])
                current = (REFERENCE-REFERENCE.mean(0)) @ rotation+REFERENCE.mean(0)
                order, info = matcher.match(REFERENCE, current, same_load_pose=True)
                self.assertEqual(order is not None, accepted, info)

    def test_cross_phase_translation_is_separate(self):
        matcher = self.matcher(maximum_center_shift_ratio=0.)
        angle = np.radians(-30.)
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        current = (REFERENCE-REFERENCE.mean(0)) @ rotation+REFERENCE.mean(0)+[80, 60]
        self.assertIsNotNone(matcher.match(REFERENCE, current)[0])

    def test_triplet_cannot_restore_far_excluded_box_by_sliding_whole_template(self):
        current = REFERENCE+[0, -60]
        support, excluded = [box(0, 101, current), box(1, 102, current)], [box(2, 103, current)]
        self.assertIsNone(match_excluded_triplet(support, excluded, REFERENCE, numbering, ROI,
            limits=TemplateMatchLimits(maximum_center_shift_ratio=.5))[0])
        match, _ = match_excluded_triplet(support, excluded, REFERENCE, numbering, ROI,
            limits=TemplateMatchLimits(maximum_center_shift_ratio=None))
        self.assertIsNotNone(match)

    def test_invalid_settings_fail_at_startup(self):
        for values in ({'minimum_scale': 0}, {'maximum_center_shift_ratio': -1},
                       {'angle_tolerance_degrees': float('nan')},
                       {'counterclockwise_angle_tolerance_degrees': 45.},
                       {'maximum_error_ratio': 2}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.matcher(**values)

    def test_process_setting_is_used_in_matcher_and_fallback(self):
        with patch.object(process_config, 'TEMPLATE_SAME_PHASE_MAX_CENTER_SHIFT_RATIO', .2):
            self.assertEqual(self.matcher().same_phase_limits.maximum_center_shift_ratio, .2)
            self.assertEqual(TemplateMatchLimits.from_config().maximum_center_shift_ratio, .2)

    def test_old_json_thresholds_cannot_override_process_settings(self):
        config = dict(image_size=[640, 480], homography=np.eye(3).tolist(),
            unload_to_load_clockwise_degrees=-30, angle_tolerance_degrees=44.,
            maximum_error_ratio=.9, template_matching={'same_phase': {'maximum_center_shift_ratio': None}},
            same_pose_mode={'enabled': False})
        matcher = SlotPerspectiveNumbering(config, (640, 480))
        self.assertEqual(matcher.angle_tolerance, process_config.TEMPLATE_CROSS_PHASE_ANGLE_TOLERANCE_DEGREES)
        self.assertEqual(matcher.same_phase_limits.maximum_center_shift_ratio,
                         process_config.TEMPLATE_SAME_PHASE_MAX_CENTER_SHIFT_RATIO)
        self.assertEqual(matcher.same_pose_enabled, process_config.TEMPLATE_SAME_POSE_MODE_ENABLED)

    def test_main_entry_passes_effective_settings_and_records_them(self):
        from industrial_inspection.tools import predict_slot_groups as prediction
        with patch.object(prediction, 'TEMPLATE_SAME_PHASE_MAX_CENTER_SHIFT_RATIO', .25, create=True):
            sequence = prediction.make_sequence(((0., 0.), (1., 0.), (1., 1.), (0., 1.)),
                (640, 480), args=SimpleNamespace(source=Path('new_video.avi')))
        matcher = sequence.load_numbering_calibration
        self.assertEqual(matcher.same_phase_limits.maximum_center_shift_ratio, .25)
        self.assertEqual(matcher.snapshot()['template_matching']['same_phase']['maximum_center_shift_ratio'], .25)
        self.assertEqual(process_config.snapshot_algorithm_config({})[
            'TEMPLATE_TRIPLET_MAX_ERROR_RATIO'], .1)

    def test_calibration_file_contains_no_algorithm_thresholds(self):
        config = json.loads(process_config.LOAD_NUMBERING_CALIBRATION_FILE.read_text(encoding='utf8'))
        self.assertTrue({'homography', 'unload_to_load_clockwise_degrees'}.issubset(config))
        self.assertFalse({'template_matching', 'angle_tolerance_degrees',
                          'maximum_error_ratio', 'same_pose_mode'}.intersection(config))


if __name__ == '__main__':
    unittest.main()
