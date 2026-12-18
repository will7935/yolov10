"""Loading slots keep physical identity when detector track IDs cross corners."""
import unittest
from pathlib import Path

import numpy as np

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.slot_track_state import SlotTrackStateStore
from industrial_inspection.tools.slot_perspective_numbering import SlotPerspectiveNumbering


POINTS = np.array([[100., 200.], [220., 220.], [110., 100.], [230., 120.]])
ROI = np.array([[0, 0], [400, 0], [400, 400], [0, 400]], dtype=np.float32)


def objects(points=POINTS, ids=(10, 11, 12, 13), states=None):
    result = []
    for i, (x, y) in enumerate(points):
        result.append(dict(track_id=ids[i], class_name='wafer_slot_'+('empty' if states is None else states[i]),
                           center=np.array([x, y]), xyxy=[x-16, y-14, x+16, y+14],
                           confidence=.95, conflict=False))
    return result


class LoadPositionTests(unittest.TestCase):
    def tracker(self, *, store=False, phase='load'):
        t = SlotGroupTracker(POINTS, group_id=2, phase=phase, confirm_seconds=0,
                             minimum_frames=4, initialization_frames=2)
        t.byte_track_ids = [10, 11, 12, 13]
        t._point_tracking_gate = 40.
        t.load_position_template_review_enabled = True
        if store:
            t.track_store = SlotTrackStateStore(t, ROI, reidentification_enabled=True)
        for now in (0., .05, .1, .15):
            raw = objects()
            if store:
                t.track_store.observe(raw, now, phase=phase)
                for i, tid in enumerate(t.byte_track_ids):
                    t.track_store.bind(tid, (phase, 2), i+1)
            t.update(raw, now, roi_contour=ROI)
        return t

    def step(self, tracker, raw, now):
        if tracker.track_store is not None:
            tracker.track_store.observe(raw, now, phase=tracker.phase)
        return tracker.update(raw, now, roi_contour=ROI)

    def crossed(self):
        return objects(ids=(10, 20, 13, 11))

    def test_lone_jump_cannot_move_a_slot_or_create_a_load_event(self):
        t = self.tracker()
        jumped = objects(states=('empty', 'empty', 'empty', 'filled'))
        jumped[3]['track_id'] = 11
        for now in (.2, .25, .3, .35, .4):
            self.step(t, [jumped[0], jumped[3]], now)
        np.testing.assert_allclose(t.reference_points[1], POINTS[1])
        self.assertEqual(t.slots[1].confirmed, 'empty')
        self.assertEqual(t.slots[1].observation, 'unknown')
        self.assertFalse(t.events)
        self.assertEqual(t._load_position_review.diagnostic['status'], 'position_rejected')

    def test_two_clear_frames_restore_roles_without_swapping_slot_states(self):
        t = self.tracker()
        self.step(t, self.crossed(), .2)
        self.assertEqual(t.byte_track_ids, [10, 11, 12, 13])
        self.step(t, self.crossed(), .25)
        self.assertEqual(t.byte_track_ids, [10, 20, 13, 11])
        np.testing.assert_allclose(t.reference_points, POINTS)
        self.assertFalse(t.events)
        for now in (.3, .35, .4, .45):
            self.step(t, objects(ids=(10, 20, 13, 11), states=('empty', 'empty', 'empty', 'filled')), now)
        self.assertEqual([(e['slot_id'], e['action']) for e in t.events], [(4, 'load')])

    def test_moved_ids_archive_wrong_slot_history_before_binding(self):
        t = self.tracker(store=True)
        t.track_store.tracks[11]['events'].append(dict(action='load', slot_id=2,
            confirmed_at=.16, time_lower=.1, time_upper=.15, **{'from': 'empty', 'to': 'filled'}))
        self.step(t, self.crossed(), .2)
        self.step(t, self.crossed(), .25)
        self.assertEqual(t.track_store.tracks[11]['slot_id'], 4)
        self.assertEqual(t.track_store.tracks[13]['slot_id'], 3)
        self.assertEqual(t.track_store.tracks[20]['slot_id'], 2)
        self.assertEqual(t.track_store.tracks[11]['logical_track_id'], 13)
        self.assertEqual(t.track_store.tracks[13]['logical_track_id'], 12)
        self.assertEqual(t.track_store.tracks[20]['logical_track_id'], 11)
        self.assertTrue(t.track_store.archived_segments[11][0]['events'])
        self.assertFalse(t.track_store.tracks[11]['events'])
        self.assertFalse(t.events)

    def test_missing_quartet_frame_resets_rebind_confirmation(self):
        t = self.tracker()
        self.step(t, self.crossed(), .2)
        self.step(t, self.crossed()[:2], .25)
        self.step(t, self.crossed(), .3)
        # The ordinary near-position fallback may already recover S2's new
        # ID; it must not silently move the two IDs crossing other roles.
        self.assertEqual(t.byte_track_ids[2:], [12, 13])
        self.assertEqual(t._load_position_review.diagnostic['stable_frames'], 1)
        self.step(t, self.crossed(), .35)
        self.assertEqual(t.byte_track_ids, [10, 20, 13, 11])

    def test_coherent_three_slot_movement_is_allowed(self):
        t = self.tracker()
        raw = objects(POINTS+[65., -20.])
        self.step(t, [raw[i] for i in (0, 1, 3)], .2)
        np.testing.assert_allclose(t.reference_points[[0, 1, 3]], (POINTS+[65., -20.])[[0, 1, 3]])
        self.assertFalse(t._load_position_review.diagnostic['rejected'])

    def test_coherent_pair_can_advance_turn_without_free_affine_fit(self):
        t = self.tracker()
        raw = objects(POINTS+[20., -10.])
        self.step(t, raw[:2], .2)
        np.testing.assert_allclose(t._load_position_review.points, POINTS+[20., -10.])

    def test_duplicate_or_occluded_fourth_box_cannot_commit_rebind(self):
        t = self.tracker()
        raw = self.crossed()
        hand = dict(class_name='hand', confidence=.95, xyxy=[200, 195, 240, 245])
        for now in (.2, .25, .3):
            self.step(t, [*raw, hand], now)
        self.assertEqual(t.byte_track_ids, [10, 11, 12, 13])

    def test_unloading_keeps_its_original_association_rules(self):
        t = self.tracker(phase='unload')
        self.step(t, objects(POINTS+[45., 0.]), .2)
        self.assertIsNone(t._load_position_review)

    def test_a_formal_predicted_layout_without_reference_waits_for_reliable_quartet(self):
        t = self.tracker()
        t._load_position_review = None
        t.initialization['inferred_slot_ids'] = [4]
        self.step(t, objects(), .2)
        self.assertEqual(t._load_position_review.diagnostic['status'], 'waiting_for_real_quartet')
        self.assertEqual(t.byte_track_ids, [10, 11, 12, 13])

    def test_video28_oblique_camera_layout_recovers_three_crossed_roles(self):
        reference = np.array([[427.8559, 280.0454], [537.3083, 315.2550],
                              [446.5165, 234.7796], [543.9151, 267.2683]])
        current = np.array([[425.98, 276.66], [537.68, 317.18], [442.47, 232.27], [555.32, 271.87]])
        t = SlotGroupTracker(reference, phase='load', group_id=3, confirm_seconds=0, minimum_frames=4)
        t.byte_track_ids = [644, 647, 642, 643]
        t._point_tracking_gate = 40.
        t.load_position_template_review_enabled = True
        t._load_perspective_numbering = SlotPerspectiveNumbering.for_source(
            Path(__file__).resolve().parents[1]/'configs/slot_numbering_perspective.json',
            'test_camera', (640, 480))
        wide_roi = np.array([[0, 0], [640, 0], [640, 480], [0, 480]], dtype=np.float32)
        t.update(objects(reference, ids=(644, 647, 642, 643)), 0., roi_contour=wide_roi)
        # First reproduce S2's ID jumping to S4 with no stationary pair.
        raw = objects(current, ids=(644, 653, 643, 647))
        t.update([raw[3]], .05, roi_contour=wide_roi)
        t.update(raw, .1, roi_contour=wide_roi)
        t.update(raw, .15, roi_contour=wide_roi)
        self.assertEqual(t.byte_track_ids, [644, 653, 643, 647])
        self.assertGreater(np.linalg.norm(t.points[2]-t.points[3]), 90.)

    def test_sequence_propagates_flag_to_new_groups(self):
        from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
        sequence = RoiGroupSequence(SlotGroupTracker(POINTS), ROI,
                                    load_position_template_review_enabled=True)
        self.assertTrue(sequence.tracker.load_position_template_review_enabled)
        self.assertTrue(sequence._new_tracker(2, phase='load').load_position_template_review_enabled)

    def test_completed_loading_does_not_delay_departure_tracking(self):
        t = self.tracker()
        t.events = [dict(slot_id=slot_id, action='load', to='filled', expected_action=True,
                         time_upper=.16+i*.001) for i, slot_id in enumerate(t.clockwise)]
        moved = objects(POINTS+[65., -20.])
        self.step(t, moved, .2)
        np.testing.assert_allclose(t.points, POINTS+[65., -20.])
        self.assertTrue(t.freeze_completed_load_bindings())

    def test_returned_valid_ids_clear_an_old_cross_slot_suspicion(self):
        t = self.tracker()
        raw = objects()
        raw[1]['center'] = POINTS[3].copy()
        raw[1]['xyxy'] = list(raw[3]['xyxy'])
        self.step(t, raw[:2], .2)
        self.assertTrue(t._load_position_review.suspect)
        self.step(t, objects(), .25)
        self.assertFalse(t._load_position_review.suspect)


if __name__ == '__main__':
    unittest.main()
