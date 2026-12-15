"""Confirm configured empty bursts and reject contact inference on held real slots."""
import unittest
import numpy as np
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.slot_track_state import SlotTrackStateStore
from industrial_inspection.tools.test_slot_group_tracker import CENTERS, detection


class UnloadEmptyAndContactTests(unittest.TestCase):
    def tracker(self, phase='unload', *, empty_frames=6):
        return SlotGroupTracker(CENTERS, phase=phase, group_id=2, confirm_seconds=0., minimum_frames=4,
            unload_empty_minimum_frames=empty_frames, load_hand_contact_seconds=0.,
            load_hand_contact_competing_slot_enabled=False)

    def filled_baseline(self, tracker):
        objects=[detection(i,'filled',track_id=i) for i in (1,2,3,4)]
        for now in (0.,.05,.1,.15):
            tracker.update(objects,now)
        return objects

    def test_first_unload_full_baseline_confirms_on_third_frame(self):
        tracker = self.tracker(empty_frames=8)
        objects = [detection(i, 'filled', track_id=i) for i in (1, 2, 3, 4)]
        for now in (0., .05):
            tracker.update(objects, now)
            self.assertEqual(tracker.slots[0].confirmed, 'unknown')
        tracker.update(objects, .1)
        self.assertEqual(tracker.slots[0].confirmed, 'filled')
        self.assertFalse(tracker.events)
        self.assertEqual(tracker.minimum_frames, 4)
        self.assertEqual(tracker.visual_confirmation_frames('empty', 'filled'), 8)

    def test_independent_track_uses_the_observation_phase_for_initial_full_baseline(self):
        # The store's rules may be from a loading tracker while an unowned
        # observation explicitly belongs to unloading (and vice versa).
        roi = np.float32([[0, 0], [300, 0], [300, 300], [0, 300]])
        for rules_phase, observation_phase, required in (('load', 'unload', 3), ('unload', 'load', 4)):
            with self.subTest(phase=observation_phase):
                tracker = self.tracker(rules_phase)
                store = SlotTrackStateStore(tracker, roi)
                for frame in range(required-1):
                    store.observe([detection(1, 'filled', track_id=1)], frame*.05,
                                  phase=observation_phase)
                    self.assertEqual(store.tracks[1]['state'].confirmed, 'unknown')
                store.observe([detection(1, 'filled', track_id=1)], (required-1)*.05,
                              phase=observation_phase)
                self.assertEqual(store.tracks[1]['state'].confirmed, 'filled')
                self.assertFalse(store.tracks[1]['events'])

    def test_loading_and_initial_empty_still_need_four_frames(self):
        for phase, observation in (('load', 'filled'), ('unload', 'empty')):
            with self.subTest(phase=phase, observation=observation):
                tracker = self.tracker(phase)
                objects = [detection(i, observation, track_id=i) for i in (1, 2, 3, 4)]
                for frame in range(3):
                    tracker.update(objects, frame*.05)
                self.assertEqual(tracker.slots[0].confirmed, 'unknown')
                tracker.update(objects, .15)
                self.assertEqual(tracker.slots[0].confirmed, observation)
        self.assertEqual(self.tracker().visual_confirmation_frames('filled', 'empty'), 4)

    def test_video28_three_frame_full_burst_survives_gap_then_requires_eight_empty(self):
        tracker = self.tracker(empty_frames=8)
        filled = [detection(i, 'filled', track_id=i) for i in (1, 2, 3, 4)]
        for now, seen in ((178.884999, True), (178.938863, False),
                          (178.992728, True), (179.046593, True), (179.100458, True),
                          (179.154323, False), (179.369782, True), (179.423647, True),
                          (179.477511, False), (180.285483, False)):
            tracker.update(filled if seen else filled[1:], now)
        self.assertEqual(tracker.slots[0].confirmed, 'filled')
        empty = [detection(1, 'empty', track_id=1), *filled[1:]]
        for frame in range(7):
            tracker.update(empty, 180.339348+frame/18.565)
            self.assertFalse(tracker.events)
        tracker.update(empty, 180.339348+7/18.565)
        self.assertEqual(len(tracker.events), 1)
        self.assertEqual(tracker.events[0]['action'], 'unload')
        self.assertAlmostEqual(tracker.events[0]['time_upper'], 180.339348)

    def test_initial_full_rule_does_not_raise_a_smaller_explicit_threshold(self):
        tracker = SlotGroupTracker(CENTERS, minimum_frames=2)
        self.assertEqual(tracker.visual_confirmation_frames('filled', 'unknown'), 2)

    def test_five_empty_frames_preserve_full_and_six_confirm_empty(self):
        tracker=self.tracker()
        objects=self.filled_baseline(tracker)
        objects[0]=detection(1,'empty',track_id=1)
        for now in (.2,.25,.3,.35,.4):
            tracker.update(objects,now)
            self.assertEqual(tracker.slots[0].confirmed,'filled')
            self.assertEqual(tracker.events,[])
        tracker.update(objects,.45)
        self.assertEqual(tracker.slots[0].confirmed,'empty')
        self.assertEqual([e['slot_id'] for e in tracker.events],[1])

    def test_full_after_five_false_empty_frames_creates_no_reversal(self):
        tracker=self.tracker()
        objects=self.filled_baseline(tracker)
        empty=[detection(1,'empty',track_id=1),*objects[1:]]
        for now in (.2,.25,.3,.35,.4): tracker.update(empty,now)
        for now in (.45,.5,.55,.6): tracker.update(objects,now)
        self.assertEqual(tracker.slots[0].confirmed,'filled')
        self.assertEqual(tracker.events,[])

    def test_eight_frame_threshold_rejects_six_frame_burst_and_retains_action_time(self):
        tracker=self.tracker(empty_frames=8)
        objects=self.filled_baseline(tracker)
        empty=[detection(1,'empty',track_id=1),*objects[1:]]
        for frame in range(6): tracker.update(empty,.2+frame*.05)
        for frame in range(4): tracker.update(objects,.5+frame*.05)
        self.assertEqual(tracker.slots[0].confirmed,'filled')
        self.assertEqual(tracker.events,[])
        for frame in range(7):
            tracker.update(empty,.7+frame*.05)
            self.assertEqual(tracker.events,[])
        tracker.update(empty,1.05)
        event,=tracker.events
        self.assertEqual((event['slot_id'],event['action']),(1,'unload'))
        self.assertAlmostEqual(event['time_upper'],.7)
        self.assertAlmostEqual(event['confirmed_at'],1.05)

    def test_eight_frames_also_apply_to_independent_tracks_before_mapping(self):
        tracker=self.tracker(empty_frames=8)
        self.assertEqual(tracker.visual_confirmation_frames('empty','unknown'),4)
        self.assertEqual(tracker.visual_confirmation_frames('empty','filled',phase='load'),4)
        tracker.reset_group(3)
        self.assertEqual(tracker.unload_empty_minimum_frames,8)
        roi=np.float32([[0,0],[300,0],[300,300],[0,300]])
        store=SlotTrackStateStore(tracker,roi)
        for now in (0.,.05,.1,.15): store.observe([detection(1,'filled',track_id=1)],now,phase='unload')
        for frame in range(7):
            store.observe([detection(1,'empty',track_id=1)],.2+frame*.05,phase='unload')
            self.assertEqual(store.tracks[1]['events'],[])
        store.observe([detection(1,'empty',track_id=1)],.55,phase='unload')
        self.assertEqual(len(store.tracks[1]['events']),1)

    def test_independent_history_uses_six_frames_before_mapping(self):
        tracker=self.tracker()
        roi=np.float32([[0,0],[300,0],[300,300],[0,300]])
        store=SlotTrackStateStore(tracker,roi)
        for now in (0.,.05,.1,.15): store.observe([detection(1,'filled',track_id=1)],now,phase='unload')
        for now in (.2,.25,.3,.35,.4): store.observe([detection(1,'empty',track_id=1)],now,phase='unload')
        self.assertEqual(store.tracks[1]['state'].confirmed,'filled')
        self.assertEqual(store.tracks[1]['events'],[])
        store.observe([detection(1,'empty',track_id=1)],.45,phase='unload')
        self.assertEqual(len(store.tracks[1]['events']),1)

    def test_loading_and_initial_empty_keep_four_frame_threshold(self):
        tracker=self.tracker()
        self.assertEqual(tracker.visual_confirmation_frames('empty','unknown'),4)
        self.assertEqual(tracker.visual_confirmation_frames('filled','empty'),4)
        self.assertEqual(tracker.visual_confirmation_frames('empty','filled',phase='load'),4)
        tracker.reset_group(3)
        self.assertEqual(tracker.unload_empty_minimum_frames,6)
        store=SlotTrackStateStore(tracker,np.float32([[0,0],[300,0],[300,300],[0,300]]))
        for now in (0.,.05,.1,.15): store.observe([detection(1,'filled',track_id=1)],now,phase='load')
        for now in (.2,.25,.3,.35): store.observe([detection(1,'empty',track_id=1)],now,phase='load')
        self.assertEqual(store.tracks[1]['state'].confirmed,'empty')

    def test_held_real_slot_cannot_acquire_new_unload_contact(self):
        tracker=self.tracker()
        objects=self.filled_baseline(tracker)
        hand=dict(class_name='hand',confidence=.95,xyxy=[185,185,215,215])
        for now in (.2,.25): tracker.update(objects[:3]+[hand],now)
        self.assertEqual(tracker.slots[3].load_contact_count,0)
        self.assertFalse(tracker.slots[3].load_contact_pending)
        for now in (.3,.5,.8,1.): tracker.update(objects[:3],now)
        self.assertEqual(tracker.slots[3].confirmed,'filled')
        self.assertEqual(tracker.events,[])
        # This also applies if provisional geometry incorrectly calls real S1 "S4".
        tracker._hand_contact_index=lambda:0
        self.assertFalse(tracker._is_hand_contact_slot(0))

    def test_genuine_inferred_contact_survives_real_box_recovery(self):
        tracker=self.tracker()
        tracker.initialization['inferred_slot_ids']=[4]
        tracker.slots[3].geometry_inferred=True
        support=[detection(i,'filled',track_id=i) for i in (1,2,3)]
        for now in (0.,.05,.1,.15): tracker.update(support,now)
        hand=dict(class_name='hand',confidence=.95,xyxy=[185,185,215,215])
        for now in (.2,.25): tracker.update(support+[hand],now)
        self.assertTrue(tracker.slots[3].load_contact_pending)
        # A real empty box now verifies the earned evidence; no new contact is needed.
        for now in (.3,.35,.4,.45,.5,.55):
            tracker.update(support+[detection(4,'empty',track_id=4)],now)
        self.assertFalse(tracker.slots[3].geometry_inferred)
        self.assertEqual(tracker.slots[3].confirmed,'empty')
        self.assertTrue(any(e['action']=='unload' and e['slot_id']==4 for e in tracker.events))

    def test_expired_prediction_contact_cannot_rearm_on_a_real_slot(self):
        tracker=self.tracker()
        slot=tracker.slots[3]
        slot.confirmed='filled'
        slot.load_contact_pending=True
        slot.load_contact_can_infer=True
        slot.load_contact_released_at=0.
        tracker._advance_hand_contact(slot,2.,True,True,3,can_infer=True)
        self.assertFalse(slot.load_contact_pending)
        self.assertEqual(slot.load_contact_count,0)


if __name__=='__main__':unittest.main()
