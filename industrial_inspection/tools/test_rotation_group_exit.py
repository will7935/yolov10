import unittest
import numpy as np

from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.slot_operation_alarms import group_operation_alarms


class RotationExitTests(unittest.TestCase):
    points = np.array([[100., 100.], [200., 100.], [100., 200.], [200., 200.]])

    def make(self):
        tracker = SlotGroupTracker(self.points, confirm_seconds=0., minimum_frames=2)
        return RoiGroupSequence(tracker, np.array([[0, 0], [300, 0], [300, 300], [0, 300]], np.float32),
            exit_min_slots=1, partial_exit_slots=1, rotation_exit_enabled=True,
            completed_exit_enabled=False, exit_direction=(0, -1))

    def boxes(self, shift=0, visible=(0, 1, 2, 3), **extra):
        return [dict(class_name='wafer_slot_empty', confidence=.95, track_id=101+i,
                     xyxy=[x-10, y-shift-10, x+10, y-shift+10], **extra)
                for i,(x,y) in enumerate(self.points) if i in visible]

    def baseline(self, sequence):
        sequence.tracker.events = [dict(slot_id=i, group_id=sequence.tracker.group_id, phase='unload', action='unload',
            expected_action=True, to='empty', time_lower=0., time_upper=.1, confirmed_at=.1)
            for i in (1,3,4,2)]
        for t in (0., .1, .2):
            sequence.update(self.boxes(), t)

    def test_large_common_motion_inside_roi_closes_completed_group_once(self):
        sequence = self.make()
        self.baseline(sequence)
        self.assertEqual(sequence.update(self.boxes(60), .3)['group_id'], 1)
        self.assertEqual(sequence.update(self.boxes(70), .4)['group_id'], 1)
        result = sequence.update(self.boxes(70), .5)
        self.assertEqual(result['group_id'], 2)
        closed, = sequence.closed_groups
        self.assertEqual(closed['close_reason'], 'observed_group_rotation')
        self.assertEqual(closed['crossed_slot_ids'], [])
        self.assertEqual(group_operation_alarms(closed['snapshot'], closed['events'], {}, .5,
                                             close_reason=closed['close_reason']), [])
        for t in (.6, .7, .8):
            sequence.update(self.boxes(70), t)
        self.assertEqual(len(sequence.closed_groups), 1)

    def test_incomplete_or_empty_candidate_waits_but_real_exit_still_alarms(self):
        for count in (0, 3):
            with self.subTest(count=count):
                sequence = self.make()
                self.baseline(sequence)
                sequence.tracker.events = sequence.tracker.events[:count]
                for t in (.3, .4, .5):
                    sequence.update(self.boxes(70), t)
                self.assertEqual(sequence.closed_groups, [])
                sequence.update(self.boxes(110), .6)
                closed, = sequence.closed_groups
                self.assertEqual(closed['close_reason'], 'observed_roi_exit')
                self.assertTrue(group_operation_alarms(closed['snapshot'], closed['events'], {}, .6,
                                                       close_reason=closed['close_reason']))

    def test_late_published_operations_preserve_the_earlier_motion_origin(self):
        sequence = self.make()
        for t in (0., .1, .2):
            sequence.update(self.boxes(), t)
        self.assertEqual(sequence.update(self.boxes(70), .3)['group_id'], 1)
        sequence.tracker.events = [dict(slot_id=i, group_id=1, phase='unload', action='unload',
            expected_action=True, to='empty', time_lower=0., time_upper=.1, confirmed_at=.1)
            for i in (1,3,4,2)]
        self.assertEqual(sequence.update(self.boxes(70), .4)['group_id'], 1)
        self.assertEqual(sequence.update(self.boxes(70), .5)['group_id'], 2)

    def test_single_point_jumps_occlusion_and_small_motion_do_not_close(self):
        for mode in ('single', 'occluded', 'small', 'local'):
            with self.subTest(mode=mode):
                sequence = self.make()
                self.baseline(sequence)
                for t in (.3, .4, .5):
                    objects = self.boxes(10 if mode == 'small' else 65,
                                         visible=(0,) if mode == 'single' else (0,1,2,3),
                                         **({'detection_source':'local_crop'} if mode == 'local' else {}))
                    if mode == 'occluded':
                        objects.append(dict(class_name='hand', confidence=.95, xyxy=[0, 0, 300, 300]))
                    sequence.update(objects, t)
                self.assertEqual(sequence.closed_groups, [])

    def test_rotation_backup_waits_for_longer_stop_without_changing_real_exit(self):
        sequence = self.make()
        sequence.rotation_exit_confirm_seconds = .3
        self.baseline(sequence)
        for t in (.3, .4, .5):
            self.assertEqual(sequence.update(self.boxes(70), t)['group_id'], 1)
        self.assertEqual(sequence.update(self.boxes(70), .6)['group_id'], 2)
        sequence = self.make()
        sequence.rotation_exit_confirm_seconds = .3
        self.baseline(sequence)
        sequence.update(self.boxes(110), .3)
        self.assertEqual(sequence.closed_groups[0]['close_reason'], 'observed_roi_exit')

    def test_near_boundary_rotation_uses_priority_window_without_requiring_exit(self):
        sequence = self.make()
        self.baseline(sequence)
        for t in (.3, .4, .5):
            self.assertEqual(sequence.update(self.boxes(98), t)['group_id'], 1)
        self.assertEqual(sequence.update(self.boxes(98), .6)['group_id'], 2)
        self.assertEqual(sequence.closed_groups[0]['close_reason'], 'observed_group_rotation')

    def test_phase_handoff_keeps_real_exit_requirement_to_protect_first_load_template(self):
        sequence = self.make()
        sequence.tracker.group_id = 5
        sequence.auto_load_after_unload = True
        self.baseline(sequence)
        for t in (.3, .4, .5):
            self.assertEqual(sequence.update(self.boxes(70), t)['phase'], 'unload')
        self.assertEqual(sequence.update(self.boxes(70), .6)['phase'], 'unload')
        self.assertEqual(sequence.update(self.boxes(110), .7)['phase'], 'load')

    def test_class_change_and_long_gap_rebase_motion_evidence(self):
        for mode in ('class', 'gap', 'new_ids'):
            with self.subTest(mode=mode):
                sequence = self.make()
                self.baseline(sequence)
                for t in (.3, .4):
                    objects = self.boxes(65)
                    if mode == 'class':
                        for obj in objects: obj['class_name'] = 'wafer_slot_filled'
                    if mode == 'new_ids':
                        for obj in objects: obj['track_id'] += 100
                    sequence.update(objects, t+2 if mode == 'gap' else t)
                self.assertEqual(sequence.closed_groups, [])

    def test_two_pixel_exit_disabled_but_original_four_pixel_exit_preserved(self):
        sequence = self.make()
        self.baseline(sequence)
        objects = self.boxes()
        objects[0]['xyxy'] = [90, -12.5, 110, 7.5]
        for t in (.3, .4): sequence.update(objects, t)
        self.assertEqual(sequence.closed_groups, [])
        objects[0]['xyxy'] = [90, -15, 110, 5]
        sequence.update(objects, .5)
        self.assertEqual(sequence.closed_groups[0]['close_reason'], 'observed_roi_exit')


if __name__ == '__main__':
    unittest.main()
