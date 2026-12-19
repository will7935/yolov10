"""Identity and handoff invariants, including ID loss during a real turn."""
from copy import deepcopy
import unittest

import numpy as np

from industrial_inspection.tools.slot_identity_handoff import associate_slots,CarrierHandoff
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker
from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence

POINTS=np.array([[100.,100.],[100.,200.],[200.,100.],[200.,200.]])
AREA=np.array([[0.,0.],[350.,0.],[350.,350.],[0.,350.]],np.float32)

def observations(points=POINTS,ids=(10,11,12,13),state='filled'):
    return [dict(class_name='wafer_slot_'+state,class_id=4 if state=='filled' else 3,
                 confidence=.95,track_id=tid,xyxy=[p[0]-12,p[1]-10,p[0]+12,p[1]+10],
                 center=np.asarray(p),conflict=False) for p,tid in zip(points,ids)]


class GeometryContinuityTests(unittest.TestCase):
    def test_common_motion_can_exceed_stationary_gate_without_changing_roles(self):
        matches,_=associate_slots(POINTS,[10,11,12,13],observations(POINTS+[0,-60]),40)
        self.assertEqual(matches,{0:0,1:1,2:2,3:3})

    def test_same_id_at_wrong_location_does_not_override_measured_peers(self):
        raw=observations();raw[0]=observations(POINTS+[100,70])[0]
        raw.append(observations(ids=(20,21,22,23))[0])
        matches,diagnostic=associate_slots(POINTS,[10,11,12,13],raw,40)
        self.assertEqual(matches[0],4)
        self.assertIn(10,diagnostic['rejected_track_ids'])

    def test_all_replacement_ids_keep_the_same_geometric_roles(self):
        matches,diagnostic=associate_slots(POINTS,[10,11,12,13],
                                         observations(POINTS+[2,-3],ids=(20,21,22,23)),40)
        self.assertEqual(matches,{0:0,1:1,2:2,3:3})
        self.assertEqual(len(diagnostic['recovered']),4)

    def test_equally_plausible_replacement_waits(self):
        raw=[observations(ids=(20,21,22,23))[0],observations(POINTS+[1,0],ids=(30,31,32,33))[0]]
        matches,_=associate_slots(POINTS,[10,11,12,13],raw,40)
        self.assertNotIn(0,matches)

    def test_rejected_known_id_cannot_be_reassigned_to_a_different_slot(self):
        raw=observations()[0]
        raw=dict(raw,center=POINTS[1].copy())
        matches,_=associate_slots(POINTS,[10,11,12,13],[raw],40)
        self.assertNotIn(1,matches)


class SlotVisitTests(unittest.TestCase):
    def make(self,points=POINTS,entry=False):
        t=SlotGroupTracker(None if entry else points,group_id=2,phase='unload',
            confirm_seconds=0,minimum_frames=2,initialization_frames=2,geometry_initialization_seconds=.1)
        if entry:t.start_incremental_entry(40)
        s=RoiGroupSequence(t,AREA,exit_min_slots=1,partial_exit_slots=1,entry_seconds=.1,
            identity_handoff_enabled=True,reidentification_enabled=True,rotation_exit_enabled=True,
            rotation_exit_confirm_seconds=.1,rotation_exit_boundary_confirm_seconds=.3,exit_direction=(0,-1))
        return s

    def test_initialization_can_wait_without_a_numbered_group(self):
        s=self.make(entry=True)
        for at in (0.,.1,.2):
            s.update([],at)
        self.assertIsNone(s.handoff.identity)
        self.assertFalse(s.closed_groups)

    def test_occluded_entry_id_updates_position_without_confirming_state_or_support(self):
        tracker=SlotGroupTracker(group_id=1,phase='load',confirm_seconds=0,
            minimum_frames=2,initialization_frames=2,initialization_seconds=.1)
        tracker.start_incremental_entry(40)
        for at in (0.,.1,.2):
            tracker.update(observations(state='empty')[:1],at)
        count=tracker._entry_support_count[0]
        self.assertEqual(tracker.slots[0].confirmed,'empty')
        for at, shift in ((.3,20),(.4,40),(.5,60)):
            points=POINTS+[shift,0]
            hand=dict(class_name='hand',confidence=.95,xyxy=[80+shift,80,120+shift,120])
            tracker.update([observations(points,state='filled')[0],hand],at)
            np.testing.assert_allclose(tracker._entry_points[0],points[0])
        self.assertEqual(tracker._entry_support_count[0],count)
        self.assertAlmostEqual(tracker._entry_seen_at[0],.2)
        self.assertEqual(tracker.slots[0].confirmed,'empty')
        self.assertEqual(tracker.slots[0].state,'unknown')
        self.assertFalse(tracker._entry_events)

    def test_formal_id_change_preserves_slot_and_baseline(self):
        s=self.make();raw=observations()
        s.update(raw,0.);s.update(raw,.1)
        slot=s.tracker.slots[0]
        for at in (.2,.3):s.update(observations(ids=(20,11,12,13)),at)
        self.assertIs(s.tracker.slots[0],slot)
        self.assertEqual(slot.confirmed,'filled')
        self.assertEqual(s.tracker.byte_track_ids[0],20)
        self.assertEqual(s.track_store.logical_id(20),10)
        self.assertFalse(s.tracker.events)

    def test_completed_unload_does_not_replace_a_missing_slot_with_another_id(self):
        s=self.make();s.update(observations(),0.);s.update(observations(),.1)
        tracker=s.tracker
        tracker.events=[dict(slot_id=i,action='unload',expected_action=True,to='empty')
                        for i in (1,2,3,4)]
        raw=observations(ids=(20,11,12,13))
        matches=tracker._associate(raw,40)
        self.assertNotIn(0,matches)
        tracker._remember_track_ids(matches,raw,tracker.byte_track_ids)
        self.assertEqual(tracker.byte_track_ids,[10,11,12,13])
        self.assertEqual(tracker._associate(observations(),40),{0:0,1:1,2:2,3:3})

    def test_superseded_id_does_not_publish_a_second_formal_slot(self):
        s=self.make();s.update(observations(),0.);s.update(observations(),.1)
        replacement=observations(ids=(20,11,12,13))
        s.update(replacement,.2)
        raw=[*replacement,observations()[0]]
        records={r['byte_track_id']:r for r in s._track_metadata(raw,s.tracker.snapshot())}
        self.assertEqual(records[20]['formal_slot_id'],1)
        self.assertIsNone(records[10]['formal_slot_id'])
        self.assertEqual(s.track_store.tracks[10]['slot_id'],1)

    def test_formal_far_same_id_is_rejected_when_two_peers_are_stationary(self):
        s=self.make();s.update(observations(),0.);s.update(observations(),.1)
        raw=observations();raw[0]=observations(POINTS+[150,80])[0]
        raw.append(observations(ids=(20,21,22,23))[0])
        s.update(raw,.2)
        self.assertEqual(s.tracker.byte_track_ids[0],20)
        self.assertIn(10,s.tracker.identity_association['rejected_track_ids'])
        self.assertFalse(s.tracker.events)

    def test_unnumbered_observation_can_continue_before_s_role_exists(self):
        s=self.make(entry=True);store=s.track_store
        store.observe(observations(),0.)
        store.observe(observations(ids=(20,11,12,13)),.1)
        s.tracker._entry_track_ids=[10]
        s.tracker._remember_track_ids({0:0},observations(ids=(20,11,12,13)),s.tracker._entry_track_ids,now=.1)
        self.assertEqual(store.logical_id(20),10)
        self.assertIsNone(store.tracks[20]['slot_id'])

    def test_closed_owner_cannot_alias_into_the_next_group(self):
        s=self.make();store=s.track_store
        store.observe(observations(),0.);store.bind(10,('unload',1),1)
        store.closed.add(('unload',1));store.observe(observations(ids=(20,11,12,13)),.1)
        self.assertFalse(store.continue_observation(10,20,('unload',2),.1,slot_id=1))
        self.assertEqual(store.logical_id(20),20)

    def test_closed_numeric_id_new_visit_archives_old_actions(self):
        s=self.make();store=s.track_store
        store.observe(observations(),0.);store.bind(10,('unload',1),1)
        store.tracks[10]['events']=[dict(action='unload',confirmed_at=.05)]
        store.closed.add(('unload',1))
        store.observe(observations(),2.,reentry_allowed=lambda p:True)
        self.assertIsNone(store.owner(10));self.assertFalse(store.tracks[10]['events'])
        self.assertEqual(store.archived_segments[10][0]['events'][0]['action'],'unload')

    def test_lost_identity_recovers_only_after_stable_three_real_support(self):
        s=self.make();s.update(observations(),0.);s.update(observations(),.1)
        slots=list(s.tracker.slots)
        s.tracker.identity_lost=True;s.tracker.last_geometry_time=.1
        replacement=observations(ids=(20,21,22,23))
        for at in (2.,2.1):
            s.update(replacement,at);self.assertTrue(s.tracker.identity_lost)
        s.update(replacement,2.2)
        self.assertFalse(s.tracker.identity_lost)
        self.assertTrue(all(a is b for a,b in zip(slots,s.tracker.slots)))

    def test_lost_same_ids_at_far_locations_do_not_restore_identity(self):
        s=self.make();s.update(observations(),0.);s.update(observations(),.1)
        s.tracker.identity_lost=True
        far=observations(POINTS+[90,80])
        for at in (2.,2.1,2.2):s.update(far,at)
        self.assertTrue(s.tracker.identity_lost)


class HandoffTests(unittest.TestCase):
    def test_cached_motion_cannot_replace_live_rotation_evidence_for_a_tracked_group(self):
        s=SlotVisitTests().make()
        s.update(observations(),0.);s.update(observations(),.1)
        s.tracker.events=[dict(slot_id=i,action='unload',expected_action=True,to='empty') for i in (1,2,3,4)]
        s.handoff.ready=True;s.handoff.support=[1,2]
        self.assertEqual(s._rotation_exit_support(s.tracker,{},.2),[])
        s.tracker.identity_lost=True
        self.assertEqual(s._rotation_exit_support(s.tracker,{},.3),[0,1])

    def move(self):
        h=CarrierHandoff(motion_ratio=.5,settle_seconds=.1,rearm_seconds=.3)
        h.bind(('unload',2),POINTS,[10,11,12,13],0.)
        for i,offset in enumerate(range(0,81,10)):
            h.observe(observations(POINTS+[0,-offset],ids=(20,21,22,23) if i>=4 else (10,11,12,13),
                state='empty' if i>=5 else 'filled'),i*.1,40,direction=np.array([0.,-1.]))
        return h

    def test_turn_evidence_survives_id_and_state_changes(self):
        h=self.move();self.assertTrue(h.moving)
        h.observe(observations(POINTS+[0,-80],ids=(20,21,22,23)),.9,40)
        h.observe(observations(POINTS+[0,-80],ids=(20,21,22,23)),1.,40)
        self.assertTrue(h.ready)

    def test_missing_old_ids_does_not_erase_turn_evidence(self):
        h=self.move()
        for at in (.9,1.,1.1):
            h.observe([],at,40,in_operation=lambda p:False,entry_layout=lambda:POINTS.copy())
        self.assertTrue(h.ready)

    def test_one_commit_and_new_stationary_reference_before_next_turn(self):
        h=self.move();first=h.close('observed_group_rotation',1.)
        self.assertIsNone(h.close('observed_roi_exit',1.1))
        h.bind(('unload',3),POINTS,[30,31,32,33],1.2)
        for at in (1.2,1.3,1.4):
            h.observe(observations(ids=(30,31,32,33)),at,40)
            self.assertFalse(h.armed)
        h.observe(observations(ids=(30,31,32,33)),1.5,40)
        self.assertTrue(h.armed);self.assertFalse(h.moving)
        self.assertEqual(h.close('observed_roi_exit',1.6)['handoff_id'],first['handoff_id']+1)

    def test_disappearance_alone_does_not_create_a_turn(self):
        h=CarrierHandoff();h.bind(('unload',2),POINTS,[10,11,12,13],0.)
        for at in (.1,1.,2.):h.observe([],at,40)
        self.assertFalse(h.moving);self.assertFalse(h.ready)

    def test_alternating_visible_pairs_do_not_integrate_box_jitter(self):
        h=CarrierHandoff();h.bind(('unload',2),POINTS,[10,11,12,13],0.)
        rng=np.random.default_rng(12)
        last=POINTS.copy()
        for frame in range(1,101):
            indices=(0,1) if frame%2 else (2,3)
            measured=POINTS+rng.uniform(-8,8,POINTS.shape)
            raw=observations(measured)
            h.observe([raw[i] for i in indices],frame*.05,40)
            last[list(indices)]=measured[list(indices)]
            np.testing.assert_allclose(h.points,last)
            self.assertFalse(h.moving)

    def test_first_real_observation_does_not_count_prediction_error_as_motion(self):
        h=CarrierHandoff();h.bind(('unload',2),POINTS,[10,11,None,None],0.)
        raw=observations(POINTS+[60,0],ids=(20,21,22,23))
        h.observe(raw[2:],.1,100)
        self.assertFalse(h.moving)
        self.assertTrue({2,3}.issubset(h.anchor_observed))

    def test_one_frame_common_jump_does_not_commit_a_turn(self):
        h=CarrierHandoff();h.bind(('load',5),POINTS,[10,11,12,13],0.)
        h.observe(observations(POINTS+[0,-60]),.1,40)
        self.assertFalse(h.moving)
        for at in (.2,.3,.4):h.observe(observations(),at,40)
        self.assertFalse(h.ready);self.assertFalse(h.moving)

    def test_measured_return_of_same_carrier_cancels_pending_motion(self):
        h=self.move();self.assertTrue(h.moving)
        for at in (.9,1.,1.1):h.observe(observations(),at,100)
        self.assertFalse(h.moving);self.assertFalse(h.ready)

    def test_roi_sequence_lost_source_can_close_incomplete_group_once(self):
        s=SlotVisitTests().make()
        s.update(observations(),0.);s.update(observations(),.1)
        for i,offset in enumerate(range(10,71,10),start=2):
            s.update(observations(POINTS+[0,-offset],ids=(20,21,22,23) if i>=5 else (10,11,12,13)),i*.1)
        s.tracker.identity_lost=True
        for at in (.9,1.,1.1):s.update(observations(POINTS+[0,-70],ids=(20,21,22,23)),at)
        self.assertEqual(len(s.closed_groups),1)  # Closing does not await next numbering.
        for at in (1.2,1.3,1.4,1.5):s.update(observations(ids=(30,31,32,33)),at)
        self.assertEqual(len(s.closed_groups),1)
        self.assertEqual(s.closed_groups[0]['group_id'],2)
        self.assertEqual(s.closed_groups[0]['close_reason'],'observed_group_rotation')
        self.assertFalse(s.closed_groups[0]['events'])
        for at in (1.6,1.7,1.8,1.9,2.):
            s.update(observations(ids=(30,31,32,33)),at)
        self.assertEqual(len(s.closed_groups),1)
        self.assertEqual(s.tracker.group_id,3)

    def test_incomplete_observed_group_does_not_close_on_moving_pair_alone(self):
        s=SlotVisitTests().make()
        s.update(observations(),0.);s.update(observations(),.1)
        for i,offset in enumerate(range(10,71,10),start=2):
            s.update(observations(POINTS+[0,-offset]),i*.1)
        for at in (.9,1.,1.1):s.update(observations(POINTS+[0,-70]),at)
        self.assertFalse(s.closed_groups)

    def test_rotation_alone_does_not_cross_unload_to_load_boundary(self):
        s=SlotVisitTests().make()
        s.tracker.group_id=5;s.auto_load_after_unload=True
        s.update(observations(),0.);s.update(observations(),.1)
        for i,offset in enumerate(range(10,71,10),start=2):
            s.update(observations(POINTS+[0,-offset]),i*.1)
        for at in (.9,1.,1.1):s.update(observations(ids=(30,31,32,33)),at)
        self.assertFalse(s.closed_groups)
        self.assertEqual(s.tracker.phase,'unload')


if __name__=='__main__':unittest.main()
