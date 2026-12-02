import unittest

import numpy as np

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker, SlotState
from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_template_reuse import inconsistent_bound_ids, match_excluded_quartet


REFERENCE = np.array([[410., 220.], [430., 280.], [530., 245.], [555., 310.]])
ROI = np.array([[300, 100], [630, 100], [630, 400], [300, 400]], dtype=np.float32)


def box(index, tid, points=REFERENCE):
    x, y = points[index]
    return dict(track_id=tid, class_name='wafer_slot_empty', confidence=.95,
                xyxy=[x-16, y-14, x+16, y+14], center=np.array([x, y]), conflict=False)


def numbering(points):
    matched = SlotGroupTracker._match_layout_order(REFERENCE, points, minimum_score=.8, minimum_gap=.2)
    return None if matched is None else matched[0]


class QuartetMatchingTests(unittest.TestCase):
    def test_bound_id_at_a_different_location_fails_common_group_geometry(self):
        tracker = SlotGroupTracker(REFERENCE, phase='load')
        tracker.byte_track_ids = [101, 102, 103, 104]
        points = REFERENCE.copy()
        points[0] = [600, 350]
        objects = [box(i, 101+i, points) for i in range(4)]
        self.assertEqual(inconsistent_bound_ids(tracker, objects, 40.), {101})

    def test_whole_group_motion_is_not_rejected_by_absolute_distance(self):
        tracker = SlotGroupTracker(REFERENCE, phase='load')
        tracker.byte_track_ids = [101, 102, 103, 104]
        objects = [box(i, 101+i, REFERENCE+[80, 0]) for i in range(4)]
        self.assertFalse(inconsistent_bound_ids(tracker, objects, 40.))

    def test_geometry_recheck_only_filters_template_reused_ids(self):
        tracker = SlotGroupTracker(REFERENCE, phase='unload')
        tracker.byte_track_ids = [101, 102, 103, 104]
        points = REFERENCE.copy()
        points[0] = [600, 350]
        objects = [box(i, 101+i, points) for i in range(4)]
        self.assertFalse(inconsistent_bound_ids(tracker, objects, 40., reused_ids={104}))
        self.assertEqual(inconsistent_bound_ids(tracker, objects, 40., reused_ids={101}), {101})

    def test_two_anchors_can_recover_two_excluded_real_boxes(self):
        result, reason = match_excluded_quartet([box(1, 102), box(3, 104)],
            [box(0, 201), box(2, 203)], numbering, {})
        self.assertEqual(reason, 'matched')
        self.assertEqual([obj['track_id'] for obj in result], [201, 102, 203, 104])

    def test_three_anchors_can_recover_one_excluded_box(self):
        result, _ = match_excluded_quartet([box(i, 100+i) for i in (0, 1, 2)],
                                           [box(3, 204)], numbering, {})
        self.assertEqual(result[-1]['track_id'], 204)

    def test_four_excluded_boxes_can_match_without_unfiltered_anchors(self):
        objects = [box(i, 201+i) for i in range(4)]
        result, reason = match_excluded_quartet([], objects, numbering, {})
        self.assertEqual(reason, 'matched')
        self.assertEqual([obj['track_id'] for obj in result], [201, 202, 203, 204])

    def test_one_unfiltered_box_can_match_with_three_excluded_boxes(self):
        result, reason = match_excluded_quartet([box(1, 102)],
            [box(i, 200+i) for i in (0, 2, 3)], numbering, {})
        self.assertEqual(reason, 'matched')
        self.assertEqual([obj['track_id'] for obj in result], [200, 102, 202, 203])

    def test_two_complete_groups_exceed_limit_and_are_not_reused(self):
        ordinary = [box(i, 100+i) for i in range(4)]
        excluded = [box(i, 200+i, REFERENCE+[250, 0]) for i in range(4)]
        result, reason = match_excluded_quartet(ordinary, excluded, numbering, {})
        self.assertIsNone(result)
        self.assertEqual(reason, 'excess_template_candidates')

    def test_excess_candidates_skip_template_work_without_selecting_a_subset(self):
        calls = []
        def match(points):
            calls.append(points)
            return numbering(points)
        objects = [box(i % 4, 200+i) for i in range(7)]
        result, reason = match_excluded_quartet([], objects, match, {})
        self.assertIsNone(result)
        self.assertEqual(reason, 'excess_template_candidates')
        self.assertFalse(calls)

    def test_six_candidates_are_allowed_with_at_most_fifteen_template_checks(self):
        objects = [box(i, 200+i) for i in range(4)]
        objects.extend(box(i, 204+j, REFERENCE+[250, 0]) for j, i in enumerate((0, 2)))
        calls = []
        def no_match(points):
            calls.append(points)
            return None
        result, reason = match_excluded_quartet([], objects, no_match, {})
        self.assertIsNone(result)
        self.assertEqual(reason, 'no_template_match')
        self.assertGreater(len(calls), 0)
        self.assertLessEqual(len(calls), 15)

    def test_multiple_valid_quartets_are_ambiguous(self):
        points = REFERENCE.copy()
        points[0] += [3, 1]
        result, reason = match_excluded_quartet([box(1, 102), box(3, 104)],
            [box(0, 201), box(0, 202, points), box(2, 203)], numbering, {})
        self.assertIsNone(result)
        self.assertEqual(reason, 'ambiguous_template_match')

    def test_existing_formal_numbers_cannot_be_swapped(self):
        result, _ = match_excluded_quartet([box(1, 102), box(3, 104)],
            [box(0, 201), box(2, 203)], numbering, {0: 102})
        self.assertIsNone(result)

    def test_old_quartet_cannot_drop_an_admitted_new_box(self):
        ordinary = [box(0, 101, REFERENCE+[300, 0]), box(1, 102), box(3, 104)]
        result, reason = match_excluded_quartet(ordinary,
            [box(0, 201), box(2, 203)], numbering, {}, old_ids={201, 203})
        self.assertIsNone(result)
        self.assertEqual(reason, 'no_template_match')

    def test_unowned_excluded_box_is_preferred_to_old_box_at_same_slot(self):
        ordinary = [box(i, 101+i) for i in (0, 1, 2)]
        for excluded in ([box(3, 204), box(3, 304)], [box(3, 304), box(3, 204)]):
            result, reason = match_excluded_quartet(ordinary, excluded, numbering, {}, old_ids={204})
            self.assertEqual(reason, 'matched')
            self.assertEqual(result[-1]['track_id'], 304)

    def test_fewest_old_boxes_wins_even_if_worse_tier_is_ambiguous(self):
        ordinary = [box(i, 101+i) for i in (0, 1, 2)]
        result, reason = match_excluded_quartet(ordinary,
            [box(3, 204), box(3, 205), box(3, 304)], numbering, {}, old_ids={204, 205})
        self.assertEqual(reason, 'matched')
        self.assertEqual(result[-1]['track_id'], 304)

    def test_ambiguous_new_choices_do_not_fall_back_to_an_old_box(self):
        ordinary = [box(i, 101+i) for i in (0, 1, 2)]
        result, reason = match_excluded_quartet(ordinary,
            [box(3, 204), box(3, 304), box(3, 305)], numbering, {}, old_ids={204})
        self.assertIsNone(result)
        self.assertEqual(reason, 'ambiguous_template_match')

    def test_old_box_can_fill_the_gap_when_the_new_candidate_fails_geometry(self):
        ordinary = [box(i, 101+i) for i in (0, 1, 2)]
        result, reason = match_excluded_quartet(ordinary,
            [box(3, 304, REFERENCE+[300, 0]), box(3, 204)], numbering, {}, old_ids={204})
        self.assertEqual(reason, 'matched')
        self.assertEqual(result[-1]['track_id'], 204)

    def test_template_match_accepts_translation_and_scale(self):
        points = REFERENCE*1.05+[4, -12]
        result, _ = match_excluded_quartet([box(1, 102, points), box(3, 104, points)],
            [box(0, 201, points), box(2, 203, points)], numbering, {})
        self.assertIsNotNone(result)

    def test_duplicate_ids_cannot_supply_four_real_slots(self):
        result, _ = match_excluded_quartet([box(1, 102), box(3, 104)],
            [box(0, 201), box(2, 102)], numbering, {})
        self.assertIsNone(result)


class TemplateReuseIntegrationTests(unittest.TestCase):
    def make(self, phase='load', enabled=True, stability_px=0.0):
        tracker = SlotGroupTracker(group_id=2, phase=phase, initialization_frames=2,
                                   initialization_seconds=.1, geometry_initialization_seconds=.1)
        tracker._g1_load_numbering_reference = REFERENCE.copy()
        tracker._s4_reference_layouts = ((1, REFERENCE.copy()),)
        sequence = RoiGroupSequence(tracker, ROI, reuse_excluded_slot_templates=enabled,
                                    excluded_template_stability_px=stability_px)
        sequence._hands = []
        sequence.state = 'entering'
        objects = [box(i, tid) for i, tid in enumerate((201, 102, 203, 104))]
        for now in (0., .1, .2):
            sequence.track_store.observe(objects, now)
        sequence.track_store.bind(201, (phase, 1), 1)
        sequence.track_store.closed.add((phase, 1))
        sequence._transition_quarantine_track_ids.add(203)
        sequence._track_rejections = {201: 'previous_group_track', 203: 'transition_roi_quarantine'}
        return sequence, objects, [objects[1], objects[3]]

    def review(self, sequence, objects, admitted):
        sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .3)
        return sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .4)

    def test_release_changes_ownership_without_inventing_operations(self):
        sequence, objects, admitted = self.make()
        result = self.review(sequence, objects, admitted)
        self.assertEqual(len(result), 4)
        self.assertEqual(sequence.track_store.owner(201), ('load', 2))
        self.assertEqual(sequence.track_store.owner(203), ('load', 2))
        self.assertEqual(sequence.track_store.archived_segments[201][0]['owner'], ('load', 1))
        self.assertFalse(sequence.tracker.events)
        self.assertEqual(sequence.track_store.tracks[201]['state'].confirmed, 'unknown')
        self.assertFalse(sequence.track_store.tracks[201]['events'])
        self.assertNotIn(203, sequence._transition_quarantine_track_ids)

    def test_switch_off_keeps_baseline_filtering(self):
        sequence, objects, admitted = self.make(enabled=False)
        self.assertEqual(self.review(sequence, objects, admitted), admitted)
        self.assertEqual(sequence.track_store.owner(201), ('load', 1))

    def test_new_quarantined_track_is_used_before_a_closed_owner_at_the_same_slot(self):
        sequence, objects, admitted = self.make()
        fresh = box(0, 301)
        sequence.track_store.observe([fresh, *objects[1:]], .21)
        sequence._transition_quarantine_track_ids.add(301)
        sequence._track_rejections[301] = 'transition_roi_quarantine'
        result = self.review(sequence, [*objects, fresh], admitted)
        self.assertEqual({obj['track_id'] for obj in result}, {301, 102, 203, 104})
        self.assertEqual(sequence.track_store.owner(201), ('load', 1))
        self.assertEqual(sequence.track_store.owner(301), ('load', 2))

    def test_all_quarantined_boxes_can_be_released_as_one_quartet(self):
        sequence, objects, _ = self.make(stability_px=15.)
        for obj in objects[1::2]:
            tid = obj['track_id']
            sequence._transition_quarantine_track_ids.add(tid)
            sequence._track_rejections[tid] = 'transition_roi_quarantine'
        # A provisional current-group track can also have been spatially blocked.
        sequence.track_store.bind(102, ('load', 2))
        current_record = sequence.track_store.tracks[102]
        result = self.review(sequence, objects, [])
        self.assertEqual(len(result), 4)
        self.assertTrue(all(sequence.track_store.owner(obj['track_id']) == ('load', 2)
                            for obj in result))
        self.assertIs(sequence.track_store.tracks[102], current_record)
        self.assertNotIn(102, sequence.track_store.archived_segments)
        self.assertEqual(sequence.track_store.tracks[201]['state'].confirmed, 'unknown')

    def test_one_unfiltered_anchor_no_longer_blocks_template_review(self):
        sequence, objects, admitted = self.make(stability_px=15.)
        sequence._transition_quarantine_track_ids.add(104)
        sequence._track_rejections[104] = 'transition_roi_quarantine'
        result = self.review(sequence, objects, admitted[:1])
        self.assertEqual(len(result), 4)
        self.assertEqual(sequence.track_store.owner(201), ('load', 2))

    def test_approved_quartet_keeps_hands_but_drops_unrelated_slot_candidates(self):
        sequence, objects, admitted = self.make(stability_px=15.)
        extra = box(0, 999, REFERENCE+[1000, 1000])
        hand = dict(class_name='hand', confidence=.9, xyxy=[380, 180, 580, 340])
        sequence.track_store.observe([*objects, extra], .21)
        result = self.review(sequence, [*objects, extra], [*admitted, extra, hand])
        self.assertEqual(len(result), 5)
        self.assertIn(hand, result)
        self.assertFalse(any(obj.get('track_id') == 999 for obj in result))
        self.assertEqual(sequence._track_rejections[999], 'outside_template_quartet')

    def seed_loading_history(self, sequence, objects):
        sequence.tracker.confirm_seconds = .1
        sequence.tracker.minimum_frames = 2
        for now in (.3, .4):
            sequence.track_store.observe(objects, now)
        filled = [dict(obj, class_name='wafer_slot_filled')
                  if obj['track_id'] in (201, 203) else obj for obj in objects]
        for now in (.5, .6):
            sequence.track_store.observe(filled, now)
        return filled

    def test_quarantined_unowned_track_keeps_empty_to_filled_evidence_and_event_time(self):
        sequence, objects, admitted = self.make()
        filled = self.seed_loading_history(sequence, objects)
        record = sequence.track_store.tracks[203]
        first_seen = record['first_seen']
        event = dict(record['events'][0])
        self.assertEqual(event['time_upper'], .5)
        sequence._reuse_excluded_by_template(filled, admitted, sequence.tracker, .7)
        self.assertEqual(len(sequence._reuse_excluded_by_template(
            filled, admitted, sequence.tracker, .8)), 4)
        self.assertIs(sequence.track_store.tracks[203], record)
        self.assertEqual(record['first_seen'], first_seen)
        self.assertEqual(record['state'].confirmed, 'filled')
        self.assertEqual(record['events'], [event])
        self.assertNotIn(203, sequence.track_store.archived_segments)
        restored = sequence.track_store.restore(SlotState(3), 203, ('load', 2), .9)
        self.assertEqual(len(restored), 1)
        self.assertEqual((restored[0]['slot_id'], restored[0]['group_id'],
                          restored[0]['time_upper'], restored[0]['confirmed_at']), (3, 2, .5, .6))
        self.assertFalse(sequence.track_store.restore(SlotState(3), 203, ('load', 2), 1.))
        # A genuinely old-group ID must still lose its old operation evidence.
        self.assertEqual(sequence.track_store.tracks[201]['state'].confirmed, 'unknown')
        self.assertFalse(sequence.track_store.tracks[201]['events'])
        self.assertEqual(len(sequence.track_store.archived_segments[201][0]['events']), 1)

    def test_unowned_empty_baseline_survives_template_release(self):
        sequence, objects, admitted = self.make()
        sequence.tracker.confirm_seconds = .1
        sequence.tracker.minimum_frames = 2
        for now in (.3, .4):
            sequence.track_store.observe(objects, now)
        confirmed_at = sequence.track_store.tracks[203]['state'].confirmed_at
        sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .5)
        sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .6)
        state = sequence.track_store.tracks[203]['state']
        self.assertEqual(state.confirmed, 'empty')
        self.assertEqual(state.confirmed_at, confirmed_at)

    def test_unowned_history_before_a_long_gap_is_not_restored(self):
        sequence, objects, admitted = self.make()
        self.seed_loading_history(sequence, objects)
        for now in (2., 2.1):
            sequence.track_store.observe(objects, now)
        sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, 2.2)
        sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, 2.3)
        self.assertEqual(sequence.track_store.owner(203), ('load', 2))
        self.assertEqual(sequence.track_store.tracks[203]['state'].confirmed, 'empty')
        self.assertFalse(sequence.track_store.tracks[203]['events'])
        self.assertFalse(sequence.track_store.restore(SlotState(3), 203, ('load', 2), 2.4))

    def test_geometry_confirmation_does_not_depend_on_state_confirmation(self):
        sequence, objects, admitted = self.make()
        for record in sequence.track_store.tracks.values():
            record['reliable_since'], record['reliable_count'] = None, 0
        sequence._hands = [dict(class_name='hand', confidence=.9,
                                xyxy=[380, 180, 580, 340])]
        self.assertEqual(len(self.review(sequence, objects, admitted)), 4)
        self.assertFalse(sequence.tracker.events)
        self.assertEqual(sequence.track_store.tracks[201]['state'].confirmed, 'unknown')

    def test_pending_group_keeps_a_verified_box_through_spatial_filter(self):
        sequence, objects, admitted = self.make()
        self.review(sequence, objects, admitted)
        sequence.pending_tracker = sequence.tracker
        sequence.tracker = SlotGroupTracker(group_id=1, phase='load')
        sequence._transition_quarantine_centers = [REFERENCE[0]]
        sequence._transition_quarantine_until = 1.
        retained = sequence._exclude_transition_quarantine([objects[0]], .5)
        self.assertEqual(len(retained), 1)

    def test_unloading_uses_unloading_template(self):
        sequence, objects, admitted = self.make(phase='unload')
        sequence.tracker._g1_load_numbering_reference = None
        self.assertEqual(len(self.review(sequence, objects, admitted)), 4)
        self.assertEqual(sequence.track_store.owner(201), ('unload', 2))

    def test_missing_phase_template_cannot_release_boxes(self):
        sequence, objects, admitted = self.make()
        sequence.tracker._g1_load_numbering_reference = None
        self.assertEqual(self.review(sequence, objects, admitted), admitted)

    def test_first_loading_group_cannot_use_an_unloading_template_to_release_boxes(self):
        sequence, objects, admitted = self.make()
        sequence.tracker.group_id = 1
        sequence.tracker._load_numbering_reference = REFERENCE.copy()
        sequence._g1_load_layout = None
        self.assertEqual(self.review(sequence, objects, admitted), admitted)
        self.assertEqual(sequence._excluded_template_diagnostic['status'], 'no_phase_template')

    def test_outside_mapping_exclusion_cannot_be_overridden(self):
        sequence, objects, admitted = self.make()
        # It may simultaneously have an earlier closed-owner rejection reason.
        sequence._outside_mapping_quarantine_track_ids.add(201)
        self.assertEqual(self.review(sequence, objects, admitted), admitted)

    def test_position_changes_restart_stability_confirmation(self):
        sequence, objects, admitted = self.make()
        sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .3)
        moved = [box(i, tid, REFERENCE+[20, 0]) for i, tid in enumerate((201, 102, 203, 104))]
        result = sequence._reuse_excluded_by_template(moved, [moved[1], moved[3]], sequence.tracker, .4)
        self.assertEqual(len(result), 2)
        self.assertEqual(sequence.track_store.owner(201), ('load', 1))

    def test_configured_fifteen_pixel_tolerance_accepts_jitter_up_to_its_boundary(self):
        for shift in (12., 15.):
            with self.subTest(shift=shift):
                sequence, objects, admitted = self.make(stability_px=15.)
                sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .3)
                moved = [box(i, tid, REFERENCE+[shift, 0])
                         for i, tid in enumerate((201, 102, 203, 104))]
                result = sequence._reuse_excluded_by_template(
                    moved, [moved[1], moved[3]], sequence.tracker, .4)
                self.assertEqual(len(result), 4)
                self.assertEqual(sequence.track_store.owner(201), ('load', 2))

    def test_jitter_over_fifteen_pixels_still_restarts_confirmation(self):
        sequence, objects, admitted = self.make(stability_px=15.)
        sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .3)
        moved = [box(i, tid, REFERENCE+[16, 0]) for i, tid in enumerate((201, 102, 203, 104))]
        result = sequence._reuse_excluded_by_template(
            moved, [moved[1], moved[3]], sequence.tracker, .4)
        self.assertEqual(len(result), 2)
        self.assertEqual(sequence.track_store.owner(201), ('load', 1))

    def test_pixel_floor_keeps_a_larger_existing_relative_tolerance(self):
        sequence, objects, admitted = self.make(stability_px=15.)
        sequence.tracker.initialization_stability_ratio = .4
        sequence._reuse_excluded_by_template(objects, admitted, sequence.tracker, .3)
        moved = [box(i, tid, REFERENCE+[22, 0]) for i, tid in enumerate((201, 102, 203, 104))]
        result = sequence._reuse_excluded_by_template(
            moved, [moved[1], moved[3]], sequence.tracker, .4)
        self.assertEqual(len(result), 4)


if __name__ == '__main__':
    unittest.main()
