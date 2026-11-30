import unittest
import numpy as np

from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection


def event(slot):
    return dict(slot_id=slot, action='load', expected_action=True,
                **{'from': 'empty', 'to': 'filled'}, time_lower=0., time_upper=slot*.1,
                confirmed_at=slot*.1, reported_at=slot*.1)


def completed_tracker():
    t = SlotGroupTracker(CENTERS, phase='load', minimum_frames=1, confirm_seconds=0.)
    t.update([detection(i, track_id=100+i) for i in range(1,5)], 0.)
    for filled in range(1,5):
        t.update([detection(i, 'filled' if i<=filled else 'empty', track_id=100+i)
                  for i in range(1,5)], filled*.1)
    return t


class CompletedLoadBindingTests(unittest.TestCase):
    def test_four_confirmed_records_freeze_the_current_slot_ids(self):
        t = completed_tracker()
        self.assertEqual(len(t.events), 4)
        self.assertTrue(t.snapshot()['load_bindings_frozen'])
        self.assertEqual(t.snapshot()['frozen_load_track_ids'], [101,102,103,104])

    def test_four_full_boxes_without_operations_do_not_freeze(self):
        t = SlotGroupTracker(CENTERS, phase='load', minimum_frames=1, confirm_seconds=0.)
        t.update([detection(i, 'filled', track_id=100+i) for i in range(1,5)], 0.)
        self.assertFalse(t.snapshot()['load_bindings_frozen'])

    def test_three_slots_and_duplicate_record_do_not_freeze(self):
        t = SlotGroupTracker(CENTERS, phase='load')
        t.events = [event(i) for i in (1,2,3,3)]
        self.assertFalse(t.freeze_completed_load_bindings())
        t.slots[3].pending_visual_event = event(4)
        self.assertFalse(t.freeze_completed_load_bindings())

    def test_new_id_cannot_replace_a_missing_completed_slot(self):
        t = completed_tracker()
        objects = [detection(i, 'filled', track_id=201 if i==1 else 100+i) for i in range(1,5)]
        r = t.update(objects, .5)
        self.assertEqual(t.byte_track_ids, [101,102,103,104])
        self.assertIn(201, [o.get('track_id') for o in r['unassigned_slot_detections']])
        self.assertEqual(len(t.events), 4)

    def test_original_ids_continue_tracking_outside_the_geometry_gate(self):
        t = completed_tracker()
        moved = CENTERS+[0., -150.]
        t.update([detection(i, 'filled', centers=moved, track_id=100+i) for i in range(1,5)], .5)
        np.testing.assert_allclose(t.points, moved)
        self.assertEqual(t.byte_track_ids, [101,102,103,104])

    def test_state_reversal_on_an_original_id_is_still_recorded(self):
        t = completed_tracker()
        r = t.update([detection(i, 'empty' if i==1 else 'filled', track_id=100+i)
                      for i in range(1,5)], .5)
        self.assertEqual(r['new_events'][0]['action'], 'unload')
        self.assertFalse(r['new_events'][0]['expected_action'])
        self.assertTrue(r['load_bindings_frozen'])

    def test_new_group_resets_the_lock(self):
        t = completed_tracker()
        t.reset_group(2, centers=CENTERS)
        self.assertFalse(t.snapshot()['load_bindings_frozen'])

    def test_unload_does_not_use_the_load_binding_lock(self):
        t = SlotGroupTracker(CENTERS, phase='unload')
        t.events = [event(i) for i in range(1,5)]
        self.assertFalse(t.freeze_completed_load_bindings())

    def test_completed_old_load_tail_cannot_recruit_a_new_id(self):
        t = completed_tracker()
        roi = np.array([[0,0],[300,0],[300,300],[0,300]], dtype=np.float32)
        seq = RoiGroupSequence(t, roi, exit_min_slots=1, partial_exit_slots=1,
                               exit_seconds=.1, entry_seconds=.1)
        old = [detection(i, 'filled', track_id=100+i) for i in range(1,5)]
        seq.update(old, .5)
        moved = CENTERS.copy()
        moved[0,1] = -10.
        three = [detection(i, 'filled', centers=moved, track_id=100+i) for i in (1,2,3)]
        seq.update(three, .6)
        seq.update(three+[detection(4, 'filled', track_id=204)], .7)
        self.assertNotEqual(seq.track_store.owner(204), ('load',1))
        self.assertEqual(seq.departing_track_ids[3], 104)

    def test_completed_ordinary_id_jump_does_not_create_a_false_unload(self):
        for enabled in (False, True):
            with self.subTest(template_reuse=enabled):
                t = completed_tracker()
                roi = np.array([[0,0],[300,0],[300,300],[0,300]], dtype=np.float32)
                seq = RoiGroupSequence(t, roi, reuse_excluded_slot_templates=enabled)
                moved = CENTERS.copy()
                moved[0] = [250, 250]
                result = seq.update([detection(i, 'empty' if i==1 else 'filled', centers=moved,
                                               track_id=100+i) for i in range(1,5)], .5)
                self.assertEqual(seq._track_rejections[101], 'group_geometry_mismatch')
                self.assertFalse(any(e['action']=='unload' for e in t.events))
                self.assertEqual(result['slots'][0]['last_confirmed_state'], 'filled')

    def test_completed_slot_at_its_original_position_can_still_reverse(self):
        t = completed_tracker()
        roi = np.array([[0,0],[300,0],[300,300],[0,300]], dtype=np.float32)
        seq = RoiGroupSequence(t, roi, reuse_excluded_slot_templates=True)
        result = seq.update([detection(i, 'empty' if i==1 else 'filled', track_id=100+i)
                             for i in range(1,5)], .5)
        self.assertTrue(any(e['action']=='unload' and e['slot_id']==1 for e in result['new_events']))

    def test_incomplete_load_and_unload_do_not_get_the_completed_load_guard(self):
        for phase in ('load', 'unload'):
            with self.subTest(phase=phase):
                t = SlotGroupTracker(CENTERS, phase=phase, minimum_frames=1, confirm_seconds=0.)
                t.update([detection(i, 'filled', track_id=100+i) for i in range(1,5)], 0.)
                roi = np.array([[0,0],[300,0],[300,300],[0,300]], dtype=np.float32)
                seq = RoiGroupSequence(t, roi, reuse_excluded_slot_templates=True)
                moved = CENTERS.copy()
                moved[0] = [250, 250]
                seq.update([detection(i, 'filled', centers=moved, track_id=100+i)
                            for i in range(1,5)], .1)
                self.assertNotEqual(seq._track_rejections.get(101), 'group_geometry_mismatch')

    def test_completed_departing_tail_rejects_a_jumped_ordinary_id(self):
        t = completed_tracker()
        roi = np.array([[0,0],[300,0],[300,300],[0,300]], dtype=np.float32)
        seq = RoiGroupSequence(t, roi)
        seq.departing_load_tracker, seq.departing_load_deadline = t, 2.
        moved = CENTERS.copy()
        moved[0] = [250, 250]
        objects = t._candidates([detection(i, 'empty' if i==1 else 'filled', centers=moved,
                                          track_id=100+i) for i in range(1,5)])
        matches = {i: next(obj for obj in objects if obj['track_id']==101+i) for i in range(4)}
        seq._verify_departing_load(matches, objects, .5)
        self.assertEqual(t.slots[0].confirmed, 'filled')
        self.assertFalse(any(e['action']=='unload' for e in t.events))


if __name__ == '__main__':
    unittest.main()
