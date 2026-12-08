import unittest
import numpy as np

from industrial_inspection.tools.slot_carrier_turn import CarrierTurnMonitor
from industrial_inspection.tools.roi_group_sequence import RoiGroupSequence
from industrial_inspection.tools.slot_group_tracker import SlotGroupTracker

ROI = np.array([[0,0],[400,0],[400,400],[0,400]],dtype=float)
POINTS = np.array([[100,100],[200,100],[100,200],[200,200]],dtype=float)


def objects(shift=0,visible=(0,1,2,3),source=None):
    return [dict(class_name='wafer_slot_filled',confidence=.95,track_id=10+i,
        xyxy=[x-10,y+shift-10,x+10,y+shift+10],detection_source=source)
        for i,(x,y) in enumerate(POINTS) if i in visible]


class IndependentTurnTests(unittest.TestCase):
    def feed(self, monitor, shift, now, visible=(0,1,2,3),source=None):
        return monitor.update(SlotGroupTracker()._candidates(objects(shift,visible,source)),now)

    def test_incomplete_unnumbered_motion_counts_once_after_settle(self):
        monitor = CarrierTurnMonitor(ROI)
        for t in [0,.1,.2,.3]:self.feed(monitor,0,t)
        self.assertIsNone(self.feed(monitor,70,.4))
        self.assertTrue(monitor.moving)
        event=None
        for t in [.5,.6,.7,.8,.9]:event=self.feed(monitor,70,t) or event
        self.assertIsNotNone(event)
        for t in [1.,1.1,1.2,1.3]:self.assertIsNone(self.feed(monitor,70,t))

    def test_single_box_motion_and_crop_boxes_do_not_count(self):
        for visible,source in [((0,),None),((0,1,2,3),'local_crop')]:
            monitor = CarrierTurnMonitor(ROI)
            for t in [0,.1,.2,.3]:self.feed(monitor,0,t,visible,source)
            for t in [.4,.5,.6,.7,.8]:self.assertIsNone(self.feed(monitor,70,t,visible,source))
            self.assertFalse(monitor.moving)

    def test_state_box_changes_do_not_supply_motion(self):
        monitor=CarrierTurnMonitor(ROI)
        for t in [0,.1,.2,.3]:self.feed(monitor,0,t)
        for t in [.4,.5,.6]:
            candidates=SlotGroupTracker()._candidates(objects(70))
            for obj in candidates:obj['class_name']='wafer_slot_empty'
            self.assertIsNone(monitor.update(candidates,t))
        self.assertFalse(monitor.moving)

    def make(self):
        return RoiGroupSequence(SlotGroupTracker(POINTS),ROI,independent_turn_enabled=True,
                                exit_min_slots=1,partial_exit_slots=1)

    def test_identity_loss_can_recover_current_group_without_increment(self):
        sequence=self.make();tracker=sequence.tracker
        for t in [0,.1,.2]:sequence.update(objects(),t)
        tracker.identity_lost=True;sequence.state='identity_uncertain'
        for t in [.3,.4,.5]:result=sequence.update(objects(),t)
        self.assertFalse(tracker.identity_lost)
        self.assertEqual(result['group_id'],1)
        self.assertEqual(sequence.closed_groups,[])

    def test_first_g1_prediction_alone_does_not_release_gate(self):
        sequence=self.make();sequence._g1_waiting_event=True
        sequence.tracker.events=[dict(action='unload',expected_action=True,inferred=True,confirmed_at=1.)]
        sequence._release_initial_g1_event_gate(dict(new_events=[]))
        self.assertTrue(sequence._g1_waiting_event)
        sequence.tracker.events.append(dict(action='unload',expected_action=True,confirmed_at=2.))
        sequence._release_initial_g1_event_gate(dict(new_events=[]))
        self.assertFalse(sequence._g1_waiting_event)

    def test_no_entry_bootstrap_deadlock_for_new_unowned_inside_frames(self):
        sequence=self.make()
        sequence.configured_direction=np.array([1.,0.])
        sequence.tracker.reset_group(2)
        sequence.tracker.start_incremental_entry(40.)
        sequence.state='entering'
        # Far from the nominal entry side, but current and not owned by an old group.
        obs=[dict(class_name='wafer_slot_filled',confidence=.95,track_id=99,xyxy=[330,90,350,110])]
        admitted,_=sequence._entry_objects(obs,1.)
        self.assertTrue(any(o.get('track_id')==99 for o in admitted))

    def test_closed_motion_tracks_cannot_count_again_while_still_visible(self):
        monitor=CarrierTurnMonitor(ROI)
        monitor.retire([10,11,12,13],0.)
        for t,shift in [(.1,0),(.5,0),(.9,70),(1.3,70),(1.7,70)]:
            self.assertIsNone(self.feed(monitor,shift,t))
        self.assertFalse(monitor.moving)
        self.assertEqual(set(monitor.closed_tracks),{10,11,12,13})
        # After a genuine long disappearance, the numeric ID may be a new incarnation.
        self.feed(monitor,0,3.1)
        self.assertEqual(monitor.closed_tracks,{})

    def test_closed_tail_cannot_supply_new_groups_single_roi_exit(self):
        sequence=self.make()
        for t in [0.,.1,.2]:sequence.update(objects(),t)
        sequence.turn_monitor.retire([10],.2)
        sequence.inside_seen[0]=(.2,np.array([100.,100.]))
        outside=dict(center=np.array([100.,410.]),xyxy=[90,400,110,420],
                     class_name='wafer_slot_filled',track_id=10,confidence=.95,conflict=False)
        self.assertTrue(sequence._observe_motion(sequence.tracker,[outside],{0:0},.3))
        self.assertEqual(sequence.crossed,{})

    def test_lost_identity_without_three_supports_does_not_advance_group(self):
        sequence=self.make()
        for t in [0.,.1,.2]:sequence.update(objects(),t)
        sequence.tracker.identity_lost=True;sequence.state='identity_uncertain'
        for t in [.3,.4,.5,.6]:sequence.update(objects(visible=(0,1)),t)
        self.assertTrue(sequence.tracker.identity_lost)
        self.assertEqual(sequence.tracker.group_id,1)
        self.assertEqual(sequence.closed_groups,[])

    def test_first_load_repositioning_does_not_advance_carrier(self):
        sequence=self.make();sequence.tracker.phase='load'
        for t,shift in [(0.,0),(.1,0),(.2,0),(.3,0),(.4,70),(.5,70),(.6,70),(.7,70),(.8,70)]:
            sequence.update(objects(shift),t)
        self.assertEqual(sequence.closed_groups,[])
        self.assertEqual(sequence.tracker.group_id,1)
        self.assertEqual(sequence.tracker.phase,'load')

    def test_two_inside_box_shifts_alone_do_not_prove_a_turn(self):
        monitor=CarrierTurnMonitor(ROI)
        for t in [0.,.1,.2,.3]:self.feed(monitor,0,t,visible=(0,1))
        for t in [.4,.5,.6,.7,.8]:self.assertIsNone(self.feed(monitor,70,t,visible=(0,1)))
        self.assertFalse(monitor.moving)

    def test_fresh_single_box_exit_needs_common_motion(self):
        sequence=self.make()
        for t in [0.,.1,.2]:sequence.update(objects(),t)
        sequence.inside_seen[0]=(.2,np.array([100.,100.]))
        outside=dict(center=np.array([100.,410.]),xyxy=[90,400,110,420],
                     class_name='wafer_slot_filled',track_id=10,confidence=.95,conflict=False)
        self.assertTrue(sequence._observe_motion(sequence.tracker,[outside],{0:0},.3))
        self.assertEqual(sequence.closed_groups,[])
        self.assertEqual(sequence.crossed,{})


if __name__=='__main__':unittest.main()
