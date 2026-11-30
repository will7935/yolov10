"""Offline regression tests for tracks missing at an ROI group handoff."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker


POINTS = np.array([[100, 100], [200, 100], [100, 200], [200, 200]], dtype=float)
ROI = np.array([[80, 80], [410, 80], [410, 310], [80, 310]], dtype=np.float32)


def slot(track_id, center):
    x, y = center
    return dict(class_name='wafer_slot_empty', confidence=.95, track_id=track_id,
                xyxy=[x-10, y-10, x+10, y+10])


def group(points=POINTS, visible=(0, 1, 2, 3)):
    return [slot(101+i, points[i]) for i in visible]


class TransitionQuarantineTests(unittest.TestCase):
    def make(self, *, enabled=True, single_exit=True, min_frames=4, phase='unload'):
        tracker = SlotGroupTracker(POINTS, phase=phase, confirm_seconds=0, minimum_frames=2,
            lost_seconds=1.2, initialization_seconds=.1, initialization_frames=2)
        sequence = RoiGroupSequence(tracker, ROI, exit_min_slots=1 if single_exit else 3,
            partial_exit_slots=1 if single_exit else 2, exit_direction=(0, -1),
            entry_seconds=.1, reject_transition_roi_detections=enabled,
            transition_quarantine_min_frames=min_frames)
        for now in (0., .1, .2):
            sequence.update(group(), now)
        return sequence

    def close(self, sequence, now=.5, extra=()):
        points = POINTS.copy()
        points[0] = [100, 75]
        result = sequence.update(group(points)+list(extra), now)
        self.assertEqual(result['group_id'], 2)
        self.assertEqual(len(sequence.closed_groups), 1)
        return result

    def observe_stable_unassigned(self, sequence, center=(350, 150)):
        for now in (.3, .35, .4, .45):
            sequence.update(group()+[slot(283, center)], now)
        self.assertIsNone(sequence.track_store.owner(283))

    def test_records_all_roi_ids_including_unassigned_and_keeps_closed_history(self):
        sequence = self.make()
        hand = dict(class_name='hand', confidence=.9, track_id=999, xyxy=[330, 130, 370, 170])
        result = sequence.update(group()+[slot(283, [350, 150]), slot(900, [450, 150]), hand], .3)
        self.assertEqual(result['roi_observed_track_ids'], [101, 102, 103, 104, 283])
        self.assertEqual(result['roi_observed_track_frame_counts'][283], 1)
        self.assertIsNone(sequence.track_store.owner(283))
        self.assertFalse(sequence.is_transition_quarantined_track(283))
        self.close(sequence)
        self.assertEqual(sequence.closed_groups[0]['roi_observed_track_ids'], [101, 102, 103, 104, 283])
        result = sequence.update([slot(309, [310, 270])], .6)
        self.assertEqual(result['roi_observed_track_ids'], [309])
        self.assertIn(283, sequence.closed_groups[0]['roi_observed_track_ids'])

    def test_upper_right_band_only_defers_new_unload_entry_tracks(self):
        sequence = self.make()
        sequence.unload_entry_upper_right_band = (300, 12)
        self.close(sequence)
        tracker = sequence.tracker
        tracker._entry_points = [np.array([320, 115]), np.array([380, 115])]
        tracker._entry_seen_at = [.5, .5]
        tracker._entry_track_ids = [309, 310]
        candidates = [slot(311, [350, 87]), slot(309, [320, 87]),
                      slot(312, [375, 108]), slot(313, [285, 87]), slot(314, [406, 175])]
        sequence.track_store.observe(candidates, .6)
        result = sequence._admit_entry_objects(candidates, tracker, .6)
        self.assertEqual({obj['track_id'] for obj in result}, {309, 312, 313, 314})
        self.assertEqual(sequence._track_rejections[311], 'unload_entry_upper_right_band')
        self.assertIsNone(sequence.track_store.owner(311))
        self.assertEqual(sequence.track_store.describe(311)['observation'], 'empty')
        self.assertIn(slot(311, [350, 103]), sequence._admit_entry_objects([slot(311, [350, 103])], tracker, .7))

        tracker.phase = 'load'
        self.assertEqual(sequence._admit_entry_objects(candidates, tracker, .7), candidates)
        tracker.phase = 'unload'
        sequence.state = 'active'
        self.assertEqual(sequence._admit_entry_objects(candidates, tracker, .7), candidates)

    def test_first_unload_group_filters_unbound_tracks_in_upper_right_band(self):
        sequence = self.make()
        sequence.unload_entry_upper_right_band = (180, 12)
        established = slot(102, [200, 87])
        incoming = slot(283, [230, 87])
        self.assertEqual(sequence._active_objects([established, incoming], .3), [established])
        self.assertEqual(sequence._track_rejections[283], 'unload_entry_upper_right_band')
        self.assertEqual(sequence._active_objects([slot(283, [230, 104])], .4), [slot(283, [230, 104])])

    def test_unload_to_load_handoff_uses_its_own_frame_threshold(self):
        tracker = SlotGroupTracker(POINTS, group_id=5, phase='unload', lost_seconds=1.2)
        sequence = RoiGroupSequence(tracker, ROI, exit_min_slots=1, partial_exit_slots=1,
            auto_load_after_unload=True, transition_quarantine_min_frames=9,
            unload_to_load_quarantine_min_frames=13)
        first = slot(283, [350, 150])
        second = slot(284, [370, 150])
        for frame in range(13):
            # The second track has one fewer observation when the last unload group leaves.
            incoming = [first, second] if frame else [first]
            points = POINTS.copy()
            if frame == 12:
                points[0] = [100, 75]
            result = sequence.update(group(points) + incoming, frame / 10)
        self.assertEqual((result['phase'], result['group_id']), ('load', 1))
        self.assertTrue(sequence.is_transition_quarantined_track(283))
        self.assertFalse(sequence.is_transition_quarantined_track(284))
        self.assertEqual(sequence.transition_quarantine_min_frames, 9)

    def test_short_lived_incoming_load_track_does_not_quarantine_its_position(self):
        sequence = self.make(phase='load')
        candidate = slot(192, [350, 270])
        sequence.update(group() + [candidate], .45)
        self.close(sequence, extra=[candidate])
        result = sequence.update([candidate, slot(309, [200, 200])], .6)
        records = {r['byte_track_id']: r for r in result['track_states']}
        self.assertEqual(records[192]['mapping_reason'], 'waiting_slot_numbering')
        self.assertEqual(records[309]['mapping_reason'], 'transition_roi_quarantine')

    def test_same_group_missing_track_restores_original_slot_without_quarantine(self):
        sequence = self.make()
        before = sequence.tracker.byte_track_ids.index(101)
        sequence.update(group(visible=(1, 2, 3)), .3)
        result = sequence.update(group(), .7)
        self.assertEqual(result['group_id'], 1)
        self.assertEqual(sequence.tracker.byte_track_ids.index(101), before)
        self.assertEqual(sequence.track_store.owner(101), ('unload', 1))
        record = next(r for r in result['track_states'] if r['byte_track_id'] == 101)
        self.assertEqual(record['mapping_reason'], 'mapped')
        self.assertFalse(sequence.is_transition_quarantined_track(101))
        self.assertEqual(sequence.closed_groups, [])

    def test_unassigned_track_missing_at_handoff_never_enters_established_next_group(self):
        sequence = self.make()
        self.observe_stable_unassigned(sequence)
        self.close(sequence)
        self.assertTrue(sequence.is_transition_quarantined_track(283))
        incoming = [slot(309, [300, 270]), slot(311, [390, 270])]
        for now in (.6, .7, .8, .9, 1., 2.):
            result = sequence.update(incoming+[slot(283, [350, 150])], now)
            record = next(r for r in result['track_states'] if r['byte_track_id'] == 283)
            self.assertEqual(record['mapping_reason'], 'transition_roi_quarantine')
            self.assertIsNone(record['group_id'])
            self.assertIsNone(record['formal_slot_id'])
        self.assertGreaterEqual(len(sequence.tracker._entry_points), 2)
        self.assertIsNone(sequence.track_store.owner(283))
        self.assertIsNone(result['transition_quarantine_until'])

    def test_missing_slot_rechecks_quarantine_and_recovers_track_history(self):
        cases = (('unload', False, True), ('unload', True, False), ('load', False, True), ('load', True, False))
        for phase, ambiguous, should_recover in cases:
            with self.subTest(phase=phase, ambiguous=ambiguous):
                sequence = self.make(phase=phase)
                sequence.tracker.allow_three_point_initialization = False
                initial, target = ('filled', 'empty') if phase == 'unload' else ('empty', 'filled')
                candidate = {**slot(283, [290, 180]), 'class_name': f'wafer_slot_{initial}'}
                alternative = slot(284, [310, 164])
                candidates = [candidate, alternative] if ambiguous else [candidate]
                for now in (.3, .35, .4, .45):
                    sequence.update(group()+candidates, now)
                self.close(sequence)
                self.assertTrue(sequence.is_transition_quarantined_track(283))

                incoming = [slot(309, [380, 180]), slot(310, [290, 270]), slot(311, [380, 270])]
                group_events = []
                for frame in range(6, 25):
                    now = frame/10
                    if frame >= 11:
                        candidate = {**candidate, 'class_name': f'wafer_slot_{target}'}
                    candidates = [candidate, alternative] if ambiguous else [candidate]
                    result = sequence.update(incoming+candidates, now)
                    group_events.extend(result['new_group_events'])
                    if frame < 19:
                        self.assertTrue(sequence.is_transition_quarantined_track(283))
                events = [event for event in sequence.all_events if event['byte_track_id'] == 283]
                if not should_recover:
                    self.assertTrue(sequence.is_transition_quarantined_track(283))
                    self.assertEqual(events, [])
                    continue
                self.assertFalse(sequence.is_transition_quarantined_track(283))
                self.assertIn(283, sequence.tracker.byte_track_ids)
                self.assertEqual(len(events), 1)
                self.assertEqual((events[0]['group_id'], events[0]['action'], events[0]['time_upper']),
                                 (2, phase, 1.1))
                recovered = [event for event in group_events if event['type'] == 'transition_track_recovered']
                self.assertEqual([event['track_id'] for event in recovered], [283])

    def test_three_point_load_handoff_reviews_only_the_historical_event(self):
        for replacement in ('same_id', 'new_id', 'known_event', 'competing', 'rotating'):
            with self.subTest(replacement=replacement):
                sequence = self.make(phase='load')
                sequence.tracker.allow_three_point_initialization = True
                candidate = slot(283, [270, 163])
                for now in (.3, .35, .4, .45):
                    sequence.update(group()+[candidate], now)
                self.close(sequence)
                incoming = [slot(309, [330, 180]), slot(310, [305, 230])]
                for frame in range(6, 21):
                    now = frame/10
                    if now >= 1.1:
                        candidate = dict(candidate, class_name='wafer_slot_filled')
                    result = sequence.update(incoming+[candidate], now)
                self.assertEqual(result['slot_numbering_status'], 'final')
                self.assertEqual(sequence.tracker.byte_track_ids, [283, 310, 309, None])
                self.assertTrue(result['slots'][3]['geometry_inferred'])
                self.assertFalse(sequence.is_transition_quarantined_track(283))
                self.assertEqual(sequence.all_events, [])

                if replacement == 'known_event':
                    prior = dict(group_id=2, slot_id=1, phase='load', action='load', expected_action=True,
                                 time_lower=1.3, time_upper=1.4, confirmed_at=1.5, reported_at=2.)
                    sequence.tracker.events.append(prior)
                    sequence.all_events.append(dict(prior))
                observations = incoming+[candidate]
                if replacement != 'same_id':
                    new = dict(slot(312, [275, 165]), class_name='wafer_slot_filled')
                    observations = incoming+[new]
                if replacement == 'competing':
                    observations.append(dict(slot(313, [264, 157]), class_name='wafer_slot_filled'))
                if replacement == 'rotating':
                    observations = [slot(309, [328, 164]), slot(310, [284, 196]), new]
                for now in (2.1, 2.2, 2.3, 2.4):
                    result = sequence.update(observations, now)
                if replacement in ('same_id', 'new_id', 'known_event'):
                    event, = sequence.all_events
                    self.assertEqual((event['byte_track_id'], event['time_upper']), (283, 1.1))
                    self.assertEqual(event.get('reassociated_to_byte_track_id'),
                                     None if replacement == 'same_id' else 312)
                    if replacement == 'known_event':
                        self.assertEqual(event['supersedes_reported_at'], 2.)
                        self.assertEqual(sequence.revised_transition_loads, 1)
                else:
                    self.assertEqual(sequence.all_events, [])
                    # Ordinary geometry can reconnect the box; ambiguity or
                    # movement still prevents inheriting the historical event.
                    self.assertEqual(sequence.tracker.byte_track_ids[0], 312)
                # A measured slot can exit while the history or S4 is still unconfirmed.
                last_incoming = observations[1:]
                exit_position = [328 if replacement == 'rotating' else 330, 74]
                result = sequence.update([slot(309, exit_position), *last_incoming], 2.5)
                self.assertEqual(result['group_id'], 3)
                unconfirmed = [event for event in result['new_group_events']
                               if event['type'] == 'transition_load_history_unconfirmed']
                self.assertEqual(len(unconfirmed), int(replacement in ('competing', 'rotating')))

    def test_other_slot_reconnects_after_transition_recovery_with_s4_hidden(self):
        for competing in (False, True):
            with self.subTest(competing=competing):
                sequence = self.make(phase='load')
                sequence.tracker.allow_three_point_initialization = True
                recovered = slot(283, [270, 163])
                for now in (.3, .35, .4, .45):
                    sequence.update(group()+[recovered], now)
                self.close(sequence)
                incoming = [slot(309, [330, 180]), slot(310, [305, 230])]
                for frame in range(6, 21):
                    result = sequence.update(incoming+[recovered], frame/10)
                self.assertEqual(sequence.tracker.byte_track_ids, [283, 310, 309, None])
                self.assertFalse(sequence.is_transition_quarantined_track(283))

                replacement = dict(slot(312, [310, 233]), class_name='wafer_slot_filled')
                objects = [incoming[0], recovered, replacement]
                if competing:
                    objects.append(dict(slot(313, [300, 233]), class_name='wafer_slot_filled'))
                for now in (2.1, 2.2, 2.3, 2.4):
                    result = sequence.update(objects, now)
                self.assertEqual(sequence.tracker.byte_track_ids[1], 310 if competing else 312)
                self.assertIsNone(sequence.tracker.byte_track_ids[3])
                self.assertTrue(result['slots'][3]['geometry_inferred'])
                events = [e for e in sequence.all_events if e['slot_id'] == 2]
                self.assertEqual(len(events), 0 if competing else 1)
                if not competing:
                    self.assertEqual((events[0]['action'], events[0]['byte_track_id']), ('load', 312))

    def test_long_missing_unassigned_id_is_recorded_without_being_quarantined(self):
        sequence = self.make()
        self.observe_stable_unassigned(sequence)
        for now in (.8, 1.3, 1.9):
            sequence.update(group(), now)
        self.close(sequence, now=2.)
        self.assertIn(283, sequence.closed_groups[0]['roi_observed_track_ids'])
        self.assertFalse(sequence.is_transition_quarantined_track(283))

    def test_latest_real_position_outside_roi_prevents_stale_inside_quarantine(self):
        sequence = self.make()
        self.observe_stable_unassigned(sequence)
        sequence.update(group()+[slot(283, [430, 150])], .47)
        self.close(sequence)
        self.assertIn(283, sequence.closed_groups[0]['roi_observed_track_ids'])
        self.assertFalse(sequence.is_transition_quarantined_track(283))

    def test_missing_track_only_quarantines_its_id_not_its_old_position(self):
        sequence = self.make()
        self.observe_stable_unassigned(sequence, center=(350, 270))
        self.close(sequence)
        result = sequence.update([slot(309, [350, 270])], .6)
        self.assertTrue(sequence.is_transition_quarantined_track(283))
        self.assertEqual(sequence.track_store.owner(309), ('unload', 2))
        record = next(r for r in result['track_states'] if r['byte_track_id'] == 309)
        self.assertEqual(record['mapping_reason'], 'waiting_slot_numbering')

    def test_disabled_quarantine_still_records_roi_ids(self):
        sequence = self.make(enabled=False)
        self.observe_stable_unassigned(sequence)
        self.close(sequence)
        self.assertIn(283, sequence.closed_groups[0]['roi_observed_track_ids'])
        self.assertFalse(sequence.is_transition_quarantined_track(283))

    def test_short_lived_id_at_handoff_keeps_spatial_quarantine_then_can_enter(self):
        sequence = self.make()
        candidate = slot(192, [350, 270])
        sequence.update(group()+[candidate], .45)
        self.close(sequence, extra=[candidate])
        self.assertFalse(sequence.is_transition_quarantined_track(192))
        self.assertEqual(sequence.closed_groups[0]['roi_observed_track_frame_counts'][192], 2)
        result = sequence.update([candidate], .6)
        record = next(r for r in result['track_states'] if r['byte_track_id'] == 192)
        self.assertEqual(record['mapping_reason'], 'transition_roi_quarantine')
        self.assertIsNone(sequence.track_store.owner(192))
        for now in (1.8, 1.9, 2., 2.1):
            result = sequence.update([candidate], now)
        self.assertEqual(sequence.track_store.owner(192), ('unload', 2))
        self.assertFalse(sequence.is_transition_quarantined_track(192))
        self.assertEqual(sequence.closed_groups[0]['roi_observed_track_frame_counts'][192], 2)
        self.assertEqual(result['roi_observed_track_frame_counts'][192], 5)

    def test_three_old_group_frames_do_not_meet_four_frame_threshold(self):
        sequence = self.make()
        candidate = slot(192, [350, 270])
        for now in (.3, .4):
            sequence.update(group()+[candidate], now)
        self.close(sequence, extra=[candidate])
        self.assertEqual(sequence.closed_groups[0]['roi_observed_track_frame_counts'][192], 3)
        self.assertFalse(sequence.is_transition_quarantined_track(192))

    def test_fourth_frame_at_handoff_is_sufficient_old_group_evidence(self):
        sequence = self.make()
        candidate = slot(283, [350, 150])
        for now in (.3, .35, .4):
            sequence.update(group()+[candidate], now)
        self.close(sequence, extra=[candidate])
        self.assertEqual(sequence.closed_groups[0]['roi_observed_track_frame_counts'][283], 4)
        self.assertTrue(sequence.is_transition_quarantined_track(283))

    def test_only_real_roi_frames_count_once_per_id_despite_short_gaps(self):
        sequence = self.make()
        candidate = slot(283, [350, 150])
        sequence.update(group()+[candidate, candidate], .3)
        result = sequence.update(group(), .35)
        self.assertEqual(result['roi_observed_track_frame_counts'][283], 1)
        result = sequence.update(group()+[slot(283, [430, 150])], .4)
        self.assertEqual(result['roi_observed_track_frame_counts'][283], 1)
        for now in (.45, .6, .7):
            result = sequence.update(group()+[candidate], now)
        self.assertEqual(result['roi_observed_track_frame_counts'][283], 4)
        self.close(sequence, now=.8)
        self.assertTrue(sequence.is_transition_quarantined_track(283))

    def test_old_group_frame_threshold_is_configurable(self):
        sequence = self.make(min_frames=5)
        self.observe_stable_unassigned(sequence)
        self.close(sequence)
        self.assertFalse(sequence.is_transition_quarantined_track(283))

    def test_closed_owner_is_excluded_even_after_long_missing_and_geometry_expiry(self):
        sequence = self.make()
        for now in (.3, .6, .9, 1.2, 1.5, 1.8):
            sequence.update(group(visible=(0, 2, 3)), now)
        moved = POINTS.copy()
        moved[0] = [100, 75]
        result = sequence.update(group(moved, visible=(0, 2, 3)), 1.9)
        self.assertEqual(result['group_id'], 2)
        self.assertEqual(sequence.closed_groups[0]['roi_observed_track_frame_counts'][102], 3)
        result = sequence.update([slot(102, POINTS[1])], 3.2)
        record = next(r for r in result['track_states'] if r['byte_track_id'] == 102)
        self.assertEqual(record['mapping_reason'], 'previous_group_track')
        self.assertEqual(sequence.track_store.owner(102), ('unload', 1))
        self.assertNotIn(102, sequence.tracker._entry_track_ids)

    def test_waiting_entry_filters_closed_owners_without_live_exit_geometry(self):
        sequence = self.make(single_exit=False)
        sequence._close(.3)
        sequence.departing_points = None
        sequence._transition_quarantine_track_ids.clear()
        sequence._transition_quarantine_centers.clear()
        result = sequence.update([slot(102, POINTS[1]), slot(309, [350, 270])], .4)
        record = next(r for r in result['track_states'] if r['byte_track_id'] == 102)
        self.assertEqual(record['mapping_reason'], 'previous_group_track')
        self.assertNotIn(102, sequence.pending_tracker.byte_track_ids)
        self.assertIn(309, sequence._group_roi_tracks[('unload', 2)])


if __name__ == '__main__':
    unittest.main()
