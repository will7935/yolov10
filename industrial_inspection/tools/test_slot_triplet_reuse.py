"""Two reliable new tracks recover exactly one excluded third slot."""
import unittest
from unittest.mock import patch

import numpy as np

from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.slot_template_reuse import match_excluded_triplet
from industrial_inspection.tools.slot_perspective_numbering import SlotPerspectiveNumbering
from industrial_inspection.tools.test_slot_template_reuse import REFERENCE, ROI, box, numbering


class TripletGeometryTests(unittest.TestCase):
    def test_unique_candidate_and_roles(self):
        match, reason = match_excluded_triplet([box(0, 101), box(1, 102)],
            [box(2, 201), box(2, 202, REFERENCE+[0, -60])], REFERENCE, numbering, ROI)
        self.assertEqual(reason, 'matched')
        self.assertEqual(match['candidate']['track_id'], 201)
        self.assertEqual(match['roles'], (0, 1, 2))
        self.assertEqual(match['missing_slot_id'], 4)

    def test_two_candidates_at_the_same_role_are_ambiguous(self):
        match, reason = match_excluded_triplet([box(0, 101), box(1, 102)],
            [box(2, 201), box(2, 202)], REFERENCE, numbering, ROI)
        self.assertIsNone(match)
        self.assertEqual(reason, 'ambiguous_triplet_match')

    def test_same_phase_rotation_bound_rejects_quarter_turn_role_swaps(self):
        square = np.array([[400., 200.], [400., 300.], [500., 200.], [500., 300.]])
        match, reason = match_excluded_triplet([box(0, 101, square), box(1, 102, square)],
            [box(2, 201, square)], square, lambda layout: np.arange(4), ROI)
        self.assertEqual(reason, 'matched')
        self.assertEqual(match['roles'], (0, 1, 2))

    def test_sheared_triangle_cannot_use_free_affine_zero_error(self):
        changed = REFERENCE.copy()
        changed[2] += [0, 35]
        match, _ = match_excluded_triplet([box(0, 101), box(1, 102)],
            [box(2, 201, changed)], REFERENCE, numbering, ROI)
        self.assertIsNone(match)

    def test_excess_candidates_are_bounded(self):
        match, reason = match_excluded_triplet([box(0, 101), box(1, 102)],
            [box(2, 201+i) for i in range(5)], REFERENCE, numbering, ROI)
        self.assertIsNone(match)
        self.assertEqual(reason, 'excess_template_candidates')

    def test_camera_distortion_is_removed_before_loading_triangle_fit(self):
        calibration = SlotPerspectiveNumbering(dict(image_size=[640, 480],
            homography=[[1, 0, 0], [0, 3, 0], [0, 0, 1]],
            unload_to_load_clockwise_degrees=-30), (640, 480))
        angle = np.radians(14)
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        plane = calibration.project(REFERENCE)
        current = calibration.unproject((plane-plane.mean(0)) @ rotation.T+plane.mean(0))
        support = [box(0, 101, current), box(1, 102, current)]
        excluded = [box(2, 201, current)]
        order = lambda points: calibration.match(REFERENCE, points, same_load_pose=True)[0]
        contour = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.float32)
        self.assertIsNone(match_excluded_triplet(support, excluded, REFERENCE, order, contour)[0])
        match, reason = match_excluded_triplet(support, excluded, REFERENCE, order,
                                              contour, calibration=calibration)
        self.assertEqual(reason, 'matched')
        self.assertEqual(match['roles'], (0, 1, 2))
        np.testing.assert_allclose(match['layout'], current, atol=1e-7)


class TripletRecoveryTests(unittest.TestCase):
    def make(self, *, old_owner=True, phase='unload'):
        tracker = SlotGroupTracker(group_id=2, phase=phase, initialization_frames=2,
            initialization_seconds=.1, geometry_initialization_seconds=.1,
            minimum_frames=2, confirm_seconds=0)
        tracker._s4_reference_layouts = ((1, REFERENCE.copy()),)
        if phase == 'load':
            tracker._g1_load_numbering_reference = REFERENCE.copy()
            tracker._load_numbering_reference = REFERENCE.copy()
        sequence = RoiGroupSequence(tracker, ROI, reuse_excluded_slot_templates=True,
                                    excluded_template_stop_seconds=.3)
        sequence.state = 'entering'
        sequence._hands = []
        tracker.start_incremental_entry(40.)
        objects = [box(i, tid) for i, tid in enumerate((101, 102, 201))]
        for obj in objects:
            obj['class_name'] = 'wafer_slot_filled'
        for now in (0., .1, .2):
            sequence.track_store.observe(objects, now)
        if old_owner:
            sequence.track_store.bind(201, (phase, 1), 2)
            sequence.track_store.closed.add((phase, 1))
        sequence._track_rejections[201] = 'previous_group_track'
        tracker.update(objects[:2], .21)
        return sequence, objects

    def review(self, sequence, objects, now):
        return sequence._reuse_excluded_by_template(objects, objects[:2], sequence.tracker, now)

    def test_exactly_two_frames_without_point_three_second_wait(self):
        sequence, objects = self.make()
        self.assertEqual(len(self.review(sequence, objects, .3)), 2)
        selected = self.review(sequence, objects, .35)
        self.assertEqual(len(selected), 3)
        self.assertEqual(sequence.track_store.owner(201), ('unload', 2))
        self.assertEqual(sequence._excluded_template_diagnostic['stable_frames'], 2)
        self.assertFalse(sequence.tracker.events)
        self.assertEqual(sequence.track_store.archived_segments[201][0]['slot_id'], 2)
        self.assertFalse(sequence.track_store.tracks[201]['events'])

    def test_recreated_unowned_record_preserves_only_its_current_segment(self):
        sequence, objects = self.make(old_owner=False)
        record = sequence.track_store.tracks[201]
        self.review(sequence, objects, .3)
        self.review(sequence, objects, .35)
        self.assertIs(sequence.track_store.tracks[201], record)
        self.assertEqual(sequence.track_store.owner(201), ('unload', 2))
        self.assertNotIn(201, sequence.track_store.archived_segments)

    def test_missing_frame_resets_consecutive_match_count(self):
        sequence, objects = self.make()
        self.review(sequence, objects, .3)
        self.review(sequence, objects[:2], .35)
        self.assertEqual(len(self.review(sequence, objects, .4)), 2)
        self.assertEqual(len(self.review(sequence, objects, .45)), 3)

    def test_ambiguous_frame_resets_count(self):
        sequence, objects = self.make()
        other = box(2, 202)
        sequence.track_store.observe([other], .1)
        sequence.track_store.observe([other], .2)
        sequence._track_rejections[202] = 'previous_group_track'
        self.review(sequence, objects, .3)
        self.assertEqual(len(self.review(sequence, [*objects, other], .35)), 2)
        self.assertEqual(len(self.review(sequence, objects, .4)), 2)

    def test_a_recovered_slot_cannot_start_a_recovery_chain(self):
        sequence, objects = self.make()
        sequence.track_store.tracks[101]['template_reuse_identity'] = ('unload', 2)
        self.review(sequence, objects, .3)
        self.assertEqual(len(self.review(sequence, objects, .35)), 2)
        self.assertEqual(sequence.track_store.owner(201), ('unload', 1))

    def test_recovery_feeds_original_three_point_numbering_without_old_slot_number(self):
        sequence, objects = self.make()
        self.review(sequence, objects, .3)
        selected = self.review(sequence, objects, .35)
        sequence.tracker.update(selected, .35, roi_contour=ROI)
        sequence.tracker.update(selected, .5, roi_contour=ROI)
        result = sequence.tracker.snapshot()
        self.assertEqual(result['slot_numbering_status'], 'final')
        self.assertEqual(sequence.tracker.byte_track_ids, [101, 102, 201, None])
        self.assertTrue(sequence.tracker.slots[3].geometry_inferred)
        self.assertFalse(sequence.tracker.events)

    def test_loading_uses_its_own_template_to_recover_excluded_third_slot(self):
        sequence, objects = self.make(phase='load')
        self.assertEqual(len(self.review(sequence, objects, .3)), 2)
        selected = self.review(sequence, objects, .35)
        self.assertEqual(len(selected), 3)
        self.assertEqual(sequence.track_store.owner(201), ('load', 2))
        self.assertFalse(sequence.track_store.tracks[201]['events'])

    def test_expired_loading_candidate_does_not_block_a_valid_triplet(self):
        sequence, objects = self.make(phase='load')
        tracker = sequence.tracker
        tracker._entry_track_ids.append(301)
        tracker._entry_points.append(np.array([600., 350.]))
        tracker._entry_seen_at.append(-10.)
        tracker._entry_support_since.append(-10.)
        tracker._entry_support_count.append(4)
        tracker._initial_seen.add(2)
        self.assertEqual(len(self.review(sequence, objects, .3)), 2)
        self.assertEqual(len(self.review(sequence, objects, .35)), 3)
        self.assertNotIn(301, tracker._entry_track_ids)
        self.assertEqual(sequence.track_store.owner(201), ('load', 2))

    def missing_loading_entry(self):
        sequence, objects = self.make(phase='load')
        tracker = sequence.tracker
        tracker._entry_track_ids = [101, 102, 201, 301]
        tracker._entry_points = [p.copy() for p in REFERENCE]
        tracker._entry_points[3] = np.array([350., 150.])
        tracker._entry_seen_at = [.2, .2, .2, -10.]
        tracker._entry_support_since = [.1]*4
        tracker._entry_support_count = [4]*4
        tracker._initial_seen = set(range(4))
        tracker._load_perspective_numbering = object()
        tracker.initialization['three_point_template_prediction'] = {'error_ratio': .05}
        return tracker, objects

    def test_stale_missing_point_yields_to_a_consistent_real_triplet(self):
        tracker, objects = self.missing_loading_entry()
        with patch.object(tracker, '_infer_entry_s4', return_value=(REFERENCE[3], [])):
            tracker._review_missing_load_entry(objects, [], .3, ROI)
        self.assertEqual(tracker._entry_track_ids, [101, 102, 201])
        self.assertEqual(tracker.initialization['missing_load_entry_review']['track_id'], 301)

    def test_short_occlusion_or_present_fourth_point_is_kept(self):
        tracker, objects = self.missing_loading_entry()
        tracker._entry_seen_at[3] = .2
        with patch.object(tracker, '_infer_entry_s4') as predict:
            tracker._review_missing_load_entry(objects, [], .3, ROI)
            predict.assert_not_called()
        tracker._entry_seen_at[3] = -10.
        with patch.object(tracker, '_infer_entry_s4') as predict:
            tracker._review_missing_load_entry([*objects, box(3, 301)], [], .3, ROI)
            predict.assert_not_called()
        self.assertEqual(len(tracker._entry_track_ids), 4)

    def test_weak_triplet_or_consistent_missing_position_cannot_remove_a_track(self):
        tracker, objects = self.missing_loading_entry()
        tracker.initialization['three_point_template_prediction']['error_ratio'] = .3
        with patch.object(tracker, '_infer_entry_s4', return_value=(REFERENCE[3], [])):
            tracker._review_missing_load_entry(objects, [], .3, ROI)
        self.assertEqual(len(tracker._entry_track_ids), 4)
        tracker.initialization['three_point_template_prediction']['error_ratio'] = .05
        with patch.object(tracker, '_infer_entry_s4', return_value=(tracker._entry_points[3]+1, [])):
            tracker._review_missing_load_entry(objects, [], .3, ROI)
        self.assertEqual(len(tracker._entry_track_ids), 4)


if __name__ == '__main__':
    unittest.main()
